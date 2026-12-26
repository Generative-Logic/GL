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
    : (∀ (x : α) (y : α), ((succ x y) → (gl_preorder N add x y))) := by
  intro x
  intro y
  intro premise_1
  -- chapter_221_line_25: GL tag task formulation.
  have row_25 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_221_line_24: GL tag expansion.
  have row_24 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_25)
  -- chapter_221_line_23: GL tag disintegration.
  have row_23 : (succ zero one) := by
    exact row_24.1.1.2
  -- chapter_221_line_22: GL tag disintegration.
  have row_22 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_24.1.1.1
  -- chapter_221_line_21: GL tag expansion.
  have row_21 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_22)
  -- chapter_221_line_20: GL tag disintegration.
  have row_20 : (gl_fXY succ N N) := by
    exact row_21.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_221_line_19: GL tag expansion.
  have row_19 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_20)
  -- chapter_221_line_18: GL tag disintegration.
  have row_18 : (gl_implication1 succ N) := by
    exact row_19.1.1.2
  -- chapter_221_line_17: GL tag expansion.
  have row_17 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_18)
  -- chapter_221_line_16: GL tag disintegration.
  have row_16 : (gl_implication0 succ N) := by
    exact row_19.1.1.1
  -- chapter_221_line_15: GL tag expansion.
  have row_15 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_16)
  -- chapter_221_line_14: GL tag task formulation.
  have row_14 : (succ x y) := by
    exact premise_1
  -- chapter_221_line_13: GL tag implication grouping.
  have row_13 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (gl_and20 «x̃» N «ỹ» N))) := by
    have auxiliary_source_1 := row_15
    have auxiliary_source_2 := row_17
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_premise
    exact ⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise)⟩
  -- chapter_221_line_12: GL tag implication.
  have row_12 : (gl_and20 zero N one N) := by
    apply row_13
    exact row_23
  -- chapter_221_line_11: GL tag expansion for integration.
  have row_11 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_221_line_10_rule: GL tag reformulation for integration and.
  have row_10_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_221_line_10: GL tag reformulation for integration and.
  have row_10 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_10_rule
  -- chapter_221_line_9: GL tag expansion.
  have row_9 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_10)
  -- chapter_221_line_8: GL tag implication.
  have row_8 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_9
    exact row_22
    exact row_23
  have rule_row_7 := peano_source_044 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_221_line_7: GL tag implication.
  have row_7 : (add x one y) := by
    apply rule_row_7
    exact row_14
  -- chapter_221_line_6: GL tag expansion.
  have row_6 : ((N zero) ∧ (N one)) := by
    simpa only [gl_and20] using (row_12)
  -- chapter_221_line_5: GL tag disintegration.
  have row_5 : (N one) := by
    exact row_6.2
  -- chapter_221_line_4: GL tag expansion for integration.
  have row_4 : ((gl_preorder N add x y) ↔ (¬ (∀ (c : α), ((N c) → (¬ (add x c y)))))) := by
    exact Iff.rfl
  -- chapter_221_line_3_rule: GL tag reformulation for integration >[bound].
  have row_3_rule : (∀ (cr3_1 : α), ((N cr3_1) → ((add x cr3_1 y) → (gl_preorder N add x y)))) := by
    intro cr3_1
    intro integration_premise_1
    intro integration_premise_2
    apply (row_4).2
    intro universal_counterexample
    exact universal_counterexample cr3_1 integration_premise_1 integration_premise_2
  -- chapter_221_line_3: GL tag reformulation for integration >[bound].
  have row_3 : (gl_implication39 N x y add) := by
    simpa only [gl_implication39] using row_3_rule
  -- chapter_221_line_2: GL tag expansion.
  have row_2 : (∀ (b : α), ((N b) → ((add x b y) → (gl_preorder N add x y)))) := by
    simpa only [gl_implication39] using (row_3)
  -- chapter_221_line_1: GL tag implication.
  have row_1 : (gl_preorder N add x y) := by
    apply row_2
    exact row_5
    exact row_7
  exact row_1

theorem gauss_source_112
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
  -- chapter_222_line_8: GL tag task formulation.
  have row_8 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_222_line_7: GL tag expansion.
  have row_7 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_8)
  -- chapter_222_line_6: GL tag disintegration.
  have row_6 : (succ zero one) := by
    exact row_7.1.1.2
  -- chapter_222_line_5: GL tag disintegration.
  have row_5 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_7.1.1.1
  -- chapter_222_line_4: GL tag expansion for integration.
  have row_4 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_222_line_3_rule: GL tag reformulation for integration and.
  have row_3_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_222_line_3: GL tag reformulation for integration and.
  have row_3 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_3_rule
  -- chapter_222_line_2: GL tag expansion.
  have row_2 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_3)
  -- chapter_222_line_1: GL tag implication.
  have row_1 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_2
    exact row_5
    exact row_6
  exact row_1

theorem gauss_source_113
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
  -- chapter_223_line_24: GL tag task formulation.
  have row_24 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_223_line_23: GL tag expansion.
  have row_23 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_24)
  -- chapter_223_line_22: GL tag disintegration.
  have row_22 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_23.1.1.1
  -- chapter_223_line_21: GL tag expansion.
  have row_21 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_22)
  -- chapter_223_line_20: GL tag disintegration.
  have row_20 : (gl_fXY succ N N) := by
    exact row_21.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_223_line_19: GL tag expansion.
  have row_19 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_20)
  -- chapter_223_line_18: GL tag disintegration.
  have row_18 : (gl_implication6 N N succ) := by
    exact row_19.1.2
  -- chapter_223_line_17: GL tag expansion.
  have row_17 : (∀ («x̃» : α), ((N «x̃») → (gl_existence0 N «x̃» succ))) := by
    simpa only [gl_implication6] using (row_18)
  -- chapter_223_line_16: GL tag disintegration.
  have row_16 : (gl_implication24 N succ add) := by
    exact row_21.1.1.1.1.1.2
  -- chapter_223_line_15: GL tag expansion.
  have row_15 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («z̃» : α), ((succ «c̃» «z̃») → (add «ã» «ỹ» «z̃»))))))))) := by
    simpa only [gl_implication24] using (row_16)
  -- chapter_223_line_14: GL tag task formulation.
  have row_14 : (succ x y) := by
    exact premise_1
  -- chapter_223_line_13: GL tag task formulation.
  have row_13 : (gl_preorder N add n x) := by
    exact premise_2
  -- chapter_223_line_12: GL tag expansion.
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
  -- chapter_223_line_11: GL tag disintegration.
  have row_11 : (N z) := by
    exact witness_row_12.1
  -- chapter_223_line_10: GL tag disintegration.
  have row_10 : (add n z x) := by
    exact witness_row_12.2
  -- chapter_223_line_9: GL tag implication.
  have row_9 : (gl_existence0 N z succ) := by
    apply row_17
    exact row_11
  -- chapter_223_line_8: GL tag expansion.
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
  -- chapter_223_line_7: GL tag disintegration.
  have row_7 : (succ z c) := by
    exact witness_row_8.2
  -- chapter_223_line_6: GL tag disintegration.
  have row_6 : (N c) := by
    exact witness_row_8.1
  -- chapter_223_line_5: GL tag implication.
  have row_5 : (add n c y) := by
    apply row_15
    exact row_11
    exact row_7
    exact row_10
    exact row_14
  -- chapter_223_line_4: GL tag expansion for integration.
  have row_4 : ((gl_preorder N add n y) ↔ (¬ (∀ (d : α), ((N d) → (¬ (add n d y)))))) := by
    exact Iff.rfl
  -- chapter_223_line_3_rule: GL tag reformulation for integration >[bound].
  have row_3_rule : (∀ (cr3_1 : α), ((N cr3_1) → ((add n cr3_1 y) → (gl_preorder N add n y)))) := by
    intro cr3_1
    intro integration_premise_1
    intro integration_premise_2
    apply (row_4).2
    intro universal_counterexample
    exact universal_counterexample cr3_1 integration_premise_1 integration_premise_2
  -- chapter_223_line_3: GL tag reformulation for integration >[bound].
  have row_3 : (gl_implication39 N n y add) := by
    simpa only [gl_implication39] using row_3_rule
  -- chapter_223_line_2: GL tag expansion.
  have row_2 : (∀ (b : α), ((N b) → ((add n b y) → (gl_preorder N add n y)))) := by
    simpa only [gl_implication39] using (row_3)
  -- chapter_223_line_1: GL tag implication.
  have row_1 : (gl_preorder N add n y) := by
    apply row_2
    exact row_6
    exact row_5
  exact row_1

theorem gauss_source_118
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
  -- chapter_228_line_10: GL tag task formulation.
  have row_10 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_228_line_9: GL tag expansion.
  have row_9 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_10)
  -- chapter_228_line_8: GL tag disintegration.
  have row_8 : (succ zero one) := by
    exact row_9.1.1.2
  -- chapter_228_line_7: GL tag disintegration.
  have row_7 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_9.1.1.1
  -- chapter_228_line_6: GL tag task formulation.
  have row_6 : (mul a b c) := by
    exact premise_1
  -- chapter_228_line_5: GL tag expansion for integration.
  have row_5 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_228_line_4_rule: GL tag reformulation for integration and.
  have row_4_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_228_line_4: GL tag reformulation for integration and.
  have row_4 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_4_rule
  -- chapter_228_line_3: GL tag expansion.
  have row_3 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_4)
  -- chapter_228_line_2: GL tag implication.
  have row_2 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_3
    exact row_7
    exact row_8
  have rule_row_1 := peano_source_065 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_228_line_1: GL tag implication.
  have row_1 : (mul b a c) := by
    apply rule_row_1
    exact row_6
  exact row_1

theorem gauss_source_119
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
  -- chapter_229_line_52: GL tag task formulation.
  have row_52 : (gl_interval N add zero m M) := by
    exact premise_1
  -- chapter_229_line_51: GL tag task formulation.
  have row_51 : (gl_sequence N add zero m f) := by
    exact premise_2
  -- chapter_229_line_50: GL tag expansion.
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
  -- chapter_229_line_49: GL tag disintegration.
  have row_49 : (gl_fXY f X N) := by
    exact witness_row_50.2
  -- chapter_229_line_48: GL tag expansion.
  have row_48 : ((((gl_implication0 f X) ∧ (gl_implication1 f N)) ∧ (gl_implication6 X N f)) ∧ (gl_implication7 X f)) := by
    simpa only [gl_fXY] using (row_49)
  -- chapter_229_line_47: GL tag disintegration.
  have row_47 : (gl_implication7 X f) := by
    exact row_48.2
  -- chapter_229_line_46: GL tag expansion.
  have row_46 : (∀ («x̃» : α), ((X «x̃») → (∀ («ỹ» : α), ((f «x̃» «ỹ») → (∀ («z̃» : α), ((f «x̃» «z̃») → («ỹ» = «z̃»))))))) := by
    simpa only [gl_implication7] using (row_47)
  -- chapter_229_line_45: GL tag disintegration.
  have row_45 : (gl_implication0 f X) := by
    exact row_48.1.1.1
  -- chapter_229_line_44: GL tag expansion.
  have row_44 : (∀ («x̃» : α) («ỹ» : α), ((f «x̃» «ỹ») → (X «x̃»))) := by
    simpa only [gl_implication0] using (row_45)
  -- chapter_229_line_43: GL tag disintegration.
  have row_43 : (gl_implication6 X N f) := by
    exact row_48.1.2
  -- chapter_229_line_42: GL tag expansion.
  have row_42 : (∀ («x̃» : α), ((X «x̃») → (gl_existence0 N «x̃» f))) := by
    simpa only [gl_implication6] using (row_43)
  -- chapter_229_line_41: GL tag disintegration.
  have row_41 : (gl_interval N add zero m X) := by
    exact witness_row_50.1
  -- chapter_229_line_40: GL tag expansion.
  have row_40 : (((((gl_implication41 X N add zero) ∧ (gl_implication42 X N add m)) ∧ (gl_implication43 N add zero m X)) ∧ (N zero)) ∧ (N m)) := by
    simpa only [gl_interval] using (row_41)
  -- chapter_229_line_39: GL tag disintegration.
  have row_39 : (gl_implication43 N add zero m X) := by
    exact row_40.1.1.2
  -- chapter_229_line_38: GL tag expansion.
  have row_38 : (∀ («m̃» : α), ((gl_preorder N add zero «m̃») → ((gl_preorder N add «m̃» m) → (X «m̃»)))) := by
    simpa only [gl_implication43] using (row_39)
  -- chapter_229_line_37: GL tag disintegration.
  have row_37 : (gl_implication42 X N add m) := by
    exact row_40.1.1.1.2
  -- chapter_229_line_36: GL tag expansion.
  have row_36 : (∀ («ñ» : α), ((X «ñ») → (gl_preorder N add «ñ» m))) := by
    simpa only [gl_implication42] using (row_37)
  -- chapter_229_line_35: GL tag disintegration.
  have row_35 : (gl_implication41 X N add zero) := by
    exact row_40.1.1.1.1
  -- chapter_229_line_34: GL tag expansion.
  have row_34 : (∀ («m̃» : α), ((X «m̃») → (gl_preorder N add zero «m̃»))) := by
    simpa only [gl_implication41] using (row_35)
  -- chapter_229_line_33: GL tag disintegration.
  have row_33 : (gl_implication1 f N) := by
    exact row_48.1.1.2
  -- chapter_229_line_32: GL tag implication composition.
  have row_32 : (∀ («m̃» : α), ((gl_preorder N add zero «m̃») → ((gl_preorder N add «m̃» m) → (gl_existence0 N «m̃» f)))) := by
    have composition_source_1 := row_38
    have composition_source_2 := row_42
    intro composition_argument_1
    intro composition_premise_0
    intro composition_premise_1
    exact composition_source_2 composition_argument_1 (composition_source_1 composition_argument_1 composition_premise_0 composition_premise_1)
  -- chapter_229_line_31: GL tag expansion.
  have row_31 : (((((gl_implication41 M N add zero) ∧ (gl_implication42 M N add m)) ∧ (gl_implication43 N add zero m M)) ∧ (N zero)) ∧ (N m)) := by
    simpa only [gl_interval] using (row_52)
  -- chapter_229_line_30: GL tag disintegration.
  have row_30 : (gl_implication42 M N add m) := by
    exact row_31.1.1.1.2
  -- chapter_229_line_29: GL tag expansion.
  have row_29 : (∀ («ñ» : α), ((M «ñ») → (gl_preorder N add «ñ» m))) := by
    simpa only [gl_implication42] using (row_30)
  -- chapter_229_line_28: GL tag disintegration.
  have row_28 : (gl_implication41 M N add zero) := by
    exact row_31.1.1.1.1
  -- chapter_229_line_27: GL tag expansion.
  have row_27 : (∀ («m̃» : α), ((M «m̃») → (gl_preorder N add zero «m̃»))) := by
    simpa only [gl_implication41] using (row_28)
  -- chapter_229_line_26: GL tag disintegration.
  have row_26 : (gl_implication43 N add zero m M) := by
    exact row_31.1.1.2
  -- chapter_229_line_25: GL tag expansion.
  have row_25 : (∀ («m̃» : α), ((gl_preorder N add zero «m̃») → ((gl_preorder N add «m̃» m) → (M «m̃»)))) := by
    simpa only [gl_implication43] using (row_26)
  -- chapter_229_line_24: GL tag expansion for integration.
  have row_24 : ((gl_implication0 f M) ↔ (∀ (x : α) (y₁ : α), ((f x y₁) → (M x)))) := by
    exact Iff.rfl
  -- chapter_229_line_23: GL tag premise element.
  have row_23 : (∀ (x : α) (y₁ : α), ((f x y₁) → (f x y₁))) := by
    intro x
    intro y₁
    intro scope_premise_1
    exact scope_premise_1
  -- chapter_229_line_22: GL tag implication.
  have row_22 : (∀ (x : α) (y₁ : α), ((f x y₁) → (X x))) := by
    intro x
    intro y₁
    intro scope_premise_1
    have scoped_fact_2 := row_23 x y₁ scope_premise_1
    apply row_44
    exact scoped_fact_2
  -- chapter_229_line_21: GL tag implication.
  have row_21 : (∀ (x : α) (y₁ : α), ((f x y₁) → (gl_preorder N add x m))) := by
    intro x
    intro y₁
    intro scope_premise_1
    have scoped_fact_2 := row_22 x y₁ scope_premise_1
    apply row_36
    exact scoped_fact_2
  -- chapter_229_line_20: GL tag implication.
  have row_20 : (∀ (x : α) (y₁ : α), ((f x y₁) → (gl_preorder N add zero x))) := by
    intro x
    intro y₁
    intro scope_premise_1
    have scoped_fact_2 := row_22 x y₁ scope_premise_1
    apply row_34
    exact scoped_fact_2
  -- chapter_229_line_19: GL tag implication.
  have row_19 : (∀ (x : α) (y₁ : α), ((f x y₁) → (M x))) := by
    intro x
    intro y₁
    intro scope_premise_1
    have scoped_fact_2 := row_20 x y₁ scope_premise_1
    have scoped_fact_3 := row_21 x y₁ scope_premise_1
    apply row_25
    exact scoped_fact_2
    exact scoped_fact_3
  -- chapter_229_line_18: GL tag expansion for integration.
  have row_18 : ((gl_implication6 M N f) ↔ (∀ (t : α), ((M t) → (gl_existence0 N t f)))) := by
    exact Iff.rfl
  -- chapter_229_line_17: GL tag premise element.
  have row_17 : (∀ (t : α), ((M t) → (M t))) := by
    intro t
    intro scope_premise_1
    exact scope_premise_1
  -- chapter_229_line_16: GL tag implication.
  have row_16 : (∀ (t : α), ((M t) → (gl_preorder N add t m))) := by
    intro t
    intro scope_premise_1
    have scoped_fact_2 := row_17 t scope_premise_1
    apply row_29
    exact scoped_fact_2
  -- chapter_229_line_15: GL tag implication.
  have row_15 : (∀ (t : α), ((M t) → (gl_preorder N add zero t))) := by
    intro t
    intro scope_premise_1
    have scoped_fact_2 := row_17 t scope_premise_1
    apply row_27
    exact scoped_fact_2
  -- chapter_229_line_14: GL tag implication.
  have row_14 : (∀ (t : α), ((M t) → (gl_existence0 N t f))) := by
    intro t
    intro scope_premise_1
    have scoped_fact_2 := row_15 t scope_premise_1
    have scoped_fact_3 := row_16 t scope_premise_1
    apply row_32
    exact scoped_fact_2
    exact scoped_fact_3
  -- chapter_229_line_13: GL tag expansion for integration.
  have row_13 : ((gl_implication7 M f) ↔ (∀ (u : α), ((M u) → (∀ (y : α), ((f u y) → (∀ (z : α), ((f u z) → (y = z)))))))) := by
    exact Iff.rfl
  -- chapter_229_line_12: GL tag premise element.
  have row_12 : (∀ (u : α), ((M u) → (∀ (y : α), ((f u y) → (∀ (z : α), ((f u z) → (M u))))))) := by
    intro u
    intro scope_premise_1
    intro y
    intro scope_premise_2
    intro z
    intro scope_premise_3
    exact scope_premise_1
  -- chapter_229_line_11: GL tag premise element.
  have row_11 : (∀ (u : α), ((M u) → (∀ (y : α), ((f u y) → (∀ (z : α), ((f u z) → (f u y))))))) := by
    intro u
    intro scope_premise_1
    intro y
    intro scope_premise_2
    intro z
    intro scope_premise_3
    exact scope_premise_2
  -- chapter_229_line_10: GL tag implication.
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
  -- chapter_229_line_9: GL tag premise element.
  have row_9 : (∀ (u : α), ((M u) → (∀ (y : α), ((f u y) → (∀ (z : α), ((f u z) → (f u z))))))) := by
    intro u
    intro scope_premise_1
    intro y
    intro scope_premise_2
    intro z
    intro scope_premise_3
    exact scope_premise_3
  -- chapter_229_line_8: GL tag implication.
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
  -- chapter_229_line_7: GL tag expansion for integration.
  have row_7 : ((gl_fXY f M N) ↔ ((((gl_implication0 f M) ∧ (gl_implication1 f N)) ∧ (gl_implication6 M N f)) ∧ (gl_implication7 M f))) := by
    exact Iff.rfl
  -- chapter_229_line_6_rule: GL tag reformulation for integration and.
  have row_6_rule : ((gl_implication0 f M) → ((gl_implication1 f N) → ((gl_implication6 M N f) → ((gl_implication7 M f) → (gl_fXY f M N))))) := by
    intro integration_premise_1
    intro integration_premise_2
    intro integration_premise_3
    intro integration_premise_4
    simp only [gl_fXY]
    exact ⟨⟨⟨integration_premise_1, integration_premise_2⟩, integration_premise_3⟩, integration_premise_4⟩
  -- chapter_229_line_6: GL tag reformulation for integration and.
  have row_6 : (gl_implication8 f M N) := by
    simpa only [gl_implication8] using row_6_rule
  -- chapter_229_line_5: GL tag expansion.
  have row_5 : ((gl_implication0 f M) → ((gl_implication1 f N) → ((gl_implication6 M N f) → ((gl_implication7 M f) → (gl_fXY f M N))))) := by
    simpa only [gl_implication8] using (row_6)
  -- chapter_229_line_4: GL tag validity name.
  have row_4 : (gl_implication6 M N f) := by
    simpa only [gl_implication6] using (row_14)
  -- chapter_229_line_3: GL tag validity name.
  have row_3 : (gl_implication7 M f) := by
    simpa only [gl_implication7] using (row_8)
  -- chapter_229_line_2: GL tag validity name.
  have row_2 : (gl_implication0 f M) := by
    simpa only [gl_implication0] using (row_19)
  -- chapter_229_line_1: GL tag implication.
  have row_1 : (gl_fXY f M N) := by
    apply row_5
    exact row_2
    exact row_33
    exact row_4
    exact row_3
  exact row_1

theorem gauss_source_120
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
  -- chapter_230_line_6: GL tag task formulation.
  have row_6 : (gl_fXY f X N) := by
    exact premise_1
  -- chapter_230_line_5: GL tag task formulation.
  have row_5 : (gl_interval N add zero m X) := by
    exact premise_2
  -- chapter_230_line_4: GL tag expansion for integration.
  have row_4 : ((gl_sequence N add zero m f) ↔ (¬ (∀ (L : GLSet α), ((gl_interval N add zero m L) → (¬ (gl_fXY f L N)))))) := by
    exact Iff.rfl
  -- chapter_230_line_3_rule: GL tag reformulation for integration >[bound].
  have row_3_rule : (∀ (cr3_1 : GLSet α), ((gl_interval N add zero m cr3_1) → ((gl_fXY f cr3_1 N) → (gl_sequence N add zero m f)))) := by
    intro cr3_1
    intro integration_premise_1
    intro integration_premise_2
    apply (row_4).2
    intro universal_counterexample
    exact universal_counterexample cr3_1 integration_premise_1 integration_premise_2
  -- chapter_230_line_3: GL tag reformulation for integration >[bound].
  have row_3 : (gl_implication47 N add zero m f) := by
    simpa only [gl_implication47] using row_3_rule
  -- chapter_230_line_2: GL tag expansion.
  have row_2 : (∀ (M : GLSet α), ((gl_interval N add zero m M) → ((gl_fXY f M N) → (gl_sequence N add zero m f)))) := by
    simpa only [gl_implication47] using (row_3)
  -- chapter_230_line_1: GL tag implication.
  have row_1 : (gl_sequence N add zero m f) := by
    apply row_2
    exact row_5
    exact row_6
  exact row_1

theorem gauss_source_121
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
  -- chapter_231_line_36: GL tag task formulation.
  have row_36 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_231_line_35: GL tag expansion.
  have row_35 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_36)
  -- chapter_231_line_34: GL tag disintegration.
  have row_34 : (succ zero one) := by
    exact row_35.1.1.2
  -- chapter_231_line_33: GL tag disintegration.
  have row_33 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_35.1.1.1
  -- chapter_231_line_32: GL tag expansion.
  have row_32 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_33)
  -- chapter_231_line_31: GL tag disintegration.
  have row_31 : (gl_implication22 N zero add) := by
    exact row_32.1.1.1.1.1.1.1.2
  -- chapter_231_line_30: GL tag expansion.
  have row_30 : (∀ («ã» : α) («c̃» : α), ((«ã» = «c̃») → ((N «ã») → ((N «c̃») → (add «ã» zero «c̃»))))) := by
    simpa only [gl_implication22] using (row_31)
  -- chapter_231_line_29: GL tag task formulation.
  have row_29 : (gl_interval N add zero m M) := by
    exact premise_1
  -- chapter_231_line_28: GL tag expansion.
  have row_28 : (((((gl_implication41 M N add zero) ∧ (gl_implication42 M N add m)) ∧ (gl_implication43 N add zero m M)) ∧ (N zero)) ∧ (N m)) := by
    simpa only [gl_interval] using (row_29)
  -- chapter_231_line_27: GL tag disintegration.
  have row_27 : (N m) := by
    exact row_28.2
  -- chapter_231_line_26: GL tag disintegration.
  have row_26 : (N zero) := by
    exact row_28.1.2
  -- chapter_231_line_25: GL tag disintegration.
  have row_25 : (gl_implication43 N add zero m M) := by
    exact row_28.1.1.2
  -- chapter_231_line_24: GL tag expansion.
  have row_24 : (∀ («m̃» : α), ((gl_preorder N add zero «m̃») → ((gl_preorder N add «m̃» m) → (M «m̃»)))) := by
    simpa only [gl_implication43] using (row_25)
  -- chapter_231_line_23: GL tag variable copy.
  have row_23 : (m = m) := by
    rfl
  -- chapter_231_line_22: GL tag symmetry of equality.
  have row_22 : (m = m) := by
    exact Eq.symm row_23
  -- chapter_231_line_21: GL tag equality1.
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
  -- chapter_231_line_20: GL tag expansion for integration.
  have row_20 : ((gl_preorder N add m m) ↔ (¬ (∀ (e : α), ((N e) → (¬ (add m e m)))))) := by
    exact Iff.rfl
  -- chapter_231_line_19_rule: GL tag reformulation for integration >[bound].
  have row_19_rule : (∀ (cr19_1 : α), ((N cr19_1) → ((add m cr19_1 m) → (gl_preorder N add m m)))) := by
    intro cr19_1
    intro integration_premise_1
    intro integration_premise_2
    apply (row_20).2
    intro universal_counterexample
    exact universal_counterexample cr19_1 integration_premise_1 integration_premise_2
  -- chapter_231_line_19: GL tag reformulation for integration >[bound].
  have row_19 : (gl_implication39 N m m add) := by
    simpa only [gl_implication39] using row_19_rule
  -- chapter_231_line_18: GL tag expansion.
  have row_18 : (∀ (d : α), ((N d) → ((add m d m) → (gl_preorder N add m m)))) := by
    simpa only [gl_implication39] using (row_19)
  -- chapter_231_line_17: GL tag implication.
  have row_17 : (add m zero m) := by
    apply row_30
    exact row_23
    exact row_27
    exact row_21
  -- chapter_231_line_16: GL tag equality1.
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
  -- chapter_231_line_15: GL tag implication.
  have row_15 : (gl_preorder N add m m) := by
    apply row_18
    exact row_26
    exact row_16
  -- chapter_231_line_14: GL tag expansion for integration.
  have row_14 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_231_line_13_rule: GL tag reformulation for integration and.
  have row_13_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_231_line_13: GL tag reformulation for integration and.
  have row_13 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_13_rule
  -- chapter_231_line_12: GL tag expansion.
  have row_12 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_13)
  -- chapter_231_line_11: GL tag implication.
  have row_11 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_12
    exact row_33
    exact row_34
  -- chapter_231_line_10: GL tag expansion for integration.
  have row_10 : ((gl_preorder N add zero m) ↔ (¬ (∀ (c : α), ((N c) → (¬ (add zero c m)))))) := by
    exact Iff.rfl
  -- chapter_231_line_9_rule: GL tag reformulation for integration >[bound].
  have row_9_rule : (∀ (cr9_1 : α), ((N cr9_1) → ((add zero cr9_1 m) → (gl_preorder N add zero m)))) := by
    intro cr9_1
    intro integration_premise_1
    intro integration_premise_2
    apply (row_10).2
    intro universal_counterexample
    exact universal_counterexample cr9_1 integration_premise_1 integration_premise_2
  -- chapter_231_line_9: GL tag reformulation for integration >[bound].
  have row_9 : (gl_implication39 N zero m add) := by
    simpa only [gl_implication39] using row_9_rule
  -- chapter_231_line_8: GL tag expansion.
  have row_8 : (∀ (b : α), ((N b) → ((add zero b m) → (gl_preorder N add zero m)))) := by
    simpa only [gl_implication39] using (row_9)
  -- chapter_231_line_7: GL tag implication.
  have row_7 : (add m zero m) := by
    apply row_30
    exact row_22
    exact row_21
    exact row_27
  have rule_row_6 := peano_source_037 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_231_line_6: GL tag implication.
  have row_6 : (add zero m m) := by
    apply rule_row_6
    exact row_7
  -- chapter_231_line_5: GL tag implication.
  have row_5 : (gl_preorder N add zero m) := by
    apply row_8
    exact row_21
    exact row_6
  -- chapter_231_line_4: GL tag equality1.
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
  -- chapter_231_line_3: GL tag equality1.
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
  -- chapter_231_line_2: GL tag implication.
  have row_2 : (M m) := by
    apply row_24
    exact row_4
    exact row_3
  -- chapter_231_line_1: GL tag equality1.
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

theorem gauss_source_126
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
    : (∀ (f : GLBinaryRelation α) (X : GLSet α), ((gl_fXY f X N) → (∀ (m : α), ((gl_sequence N add zero m f) → (gl_interval N add zero m X))))) := by
  intro f
  intro X
  intro premise_1
  intro m
  intro premise_2
  -- chapter_238_line_53: GL tag task formulation.
  have row_53 : (gl_fXY f X N) := by
    exact premise_1
  -- chapter_238_line_52: GL tag task formulation.
  have row_52 : (gl_sequence N add zero m f) := by
    exact premise_2
  -- chapter_238_line_51: GL tag expansion.
  have row_51 : ((((gl_implication0 f X) ∧ (gl_implication1 f N)) ∧ (gl_implication6 X N f)) ∧ (gl_implication7 X f)) := by
    simpa only [gl_fXY] using (row_53)
  -- chapter_238_line_50: GL tag disintegration.
  have row_50 : (gl_implication0 f X) := by
    exact row_51.1.1.1
  -- chapter_238_line_49: GL tag expansion.
  have row_49 : (∀ («x̃» : α) («ỹ» : α), ((f «x̃» «ỹ») → (X «x̃»))) := by
    simpa only [gl_implication0] using (row_50)
  -- chapter_238_line_48: GL tag disintegration.
  have row_48 : (gl_implication6 X N f) := by
    exact row_51.1.2
  -- chapter_238_line_47: GL tag expansion.
  have row_47 : (∀ («x̃» : α), ((X «x̃») → (gl_existence0 N «x̃» f))) := by
    simpa only [gl_implication6] using (row_48)
  -- chapter_238_line_46: GL tag expansion.
  have row_46 : (¬ (∀ (Y : GLSet α), ((gl_interval N add zero m Y) → (¬ (gl_fXY f Y N))))) := by
    simpa only [gl_sequence] using (row_52)
  have exists_row_46 : ∃ (Y : GLSet α), ((gl_interval N add zero m Y) ∧ (gl_fXY f Y N)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_46
      intro Y counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨Y, counterexample_premise_0, counterexample_head⟩
  obtain ⟨Y, witness_row_46⟩ := exists_row_46
  -- chapter_238_line_45: GL tag disintegration.
  have row_45 : (gl_fXY f Y N) := by
    exact witness_row_46.2
  -- chapter_238_line_44: GL tag expansion.
  have row_44 : ((((gl_implication0 f Y) ∧ (gl_implication1 f N)) ∧ (gl_implication6 Y N f)) ∧ (gl_implication7 Y f)) := by
    simpa only [gl_fXY] using (row_45)
  -- chapter_238_line_43: GL tag disintegration.
  have row_43 : (gl_implication6 Y N f) := by
    exact row_44.1.2
  -- chapter_238_line_42: GL tag expansion.
  have row_42 : (∀ («x̃» : α), ((Y «x̃») → (gl_existence0 N «x̃» f))) := by
    simpa only [gl_implication6] using (row_43)
  -- chapter_238_line_41: GL tag disintegration.
  have row_41 : (gl_implication0 f Y) := by
    exact row_44.1.1.1
  -- chapter_238_line_40: GL tag expansion.
  have row_40 : (∀ («x̃» : α) («ỹ» : α), ((f «x̃» «ỹ») → (Y «x̃»))) := by
    simpa only [gl_implication0] using (row_41)
  -- chapter_238_line_39: GL tag disintegration.
  have row_39 : (gl_interval N add zero m Y) := by
    exact witness_row_46.1
  -- chapter_238_line_38: GL tag expansion.
  have row_38 : (((((gl_implication41 Y N add zero) ∧ (gl_implication42 Y N add m)) ∧ (gl_implication43 N add zero m Y)) ∧ (N zero)) ∧ (N m)) := by
    simpa only [gl_interval] using (row_39)
  -- chapter_238_line_37: GL tag disintegration.
  have row_37 : (gl_implication43 N add zero m Y) := by
    exact row_38.1.1.2
  -- chapter_238_line_36: GL tag expansion.
  have row_36 : (∀ («m̃» : α), ((gl_preorder N add zero «m̃») → ((gl_preorder N add «m̃» m) → (Y «m̃»)))) := by
    simpa only [gl_implication43] using (row_37)
  -- chapter_238_line_35: GL tag disintegration.
  have row_35 : (gl_implication42 Y N add m) := by
    exact row_38.1.1.1.2
  -- chapter_238_line_34: GL tag expansion.
  have row_34 : (∀ («ñ» : α), ((Y «ñ») → (gl_preorder N add «ñ» m))) := by
    simpa only [gl_implication42] using (row_35)
  -- chapter_238_line_33: GL tag disintegration.
  have row_33 : (gl_implication41 Y N add zero) := by
    exact row_38.1.1.1.1
  -- chapter_238_line_32: GL tag expansion.
  have row_32 : (∀ («m̃» : α), ((Y «m̃») → (gl_preorder N add zero «m̃»))) := by
    simpa only [gl_implication41] using (row_33)
  -- chapter_238_line_31: GL tag disintegration.
  have row_31 : (N zero) := by
    exact row_38.1.2
  -- chapter_238_line_30: GL tag disintegration.
  have row_30 : (N m) := by
    exact row_38.2
  -- chapter_238_line_29: GL tag expansion for integration.
  have row_29 : ((gl_implication42 X N add m) ↔ (∀ (n : α), ((X n) → (gl_preorder N add n m)))) := by
    exact Iff.rfl
  -- chapter_238_line_28: GL tag premise element.
  have row_28 : (∀ (n : α), ((X n) → (X n))) := by
    intro n
    intro scope_premise_1
    exact scope_premise_1
  -- chapter_238_line_27: GL tag implication.
  have row_27 : (∀ (n : α), ((X n) → (gl_existence0 N n f))) := by
    intro n
    intro scope_premise_1
    have scoped_fact_2 := row_28 n scope_premise_1
    apply row_47
    exact scoped_fact_2
  -- chapter_238_line_26: GL tag expansion.
  have row_26 : (∀ (n : α), ((X n) → (¬ (∀ (t : α), ((N t) → (¬ (f n t))))))) := by
    simpa only [gl_existence0] using (row_27)
  -- chapter_238_line_25: GL tag disintegration.
  have row_25 : (∀ (n : α), ((X n) → (∃ (t : α), (f n t)))) := by
    intro n
    intro scope_premise_1
    have scoped_fact_1 := row_26 n scope_premise_1
    have counterexample_exists : ∃ (t : α), ((N t) ∧ (f n t)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply scoped_fact_1
      intro t counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨t, counterexample_premise_0, counterexample_head⟩
    obtain ⟨t, scoped_witness_bundle⟩ := counterexample_exists
    exact ⟨t, scoped_witness_bundle.2⟩
  -- chapter_238_line_24: GL tag implication.
  have row_24 : (∀ (n : α), ((X n) → (Y n))) := by
    intro n
    intro scope_premise_1
    obtain ⟨t, witness_guard_1⟩ := row_25 n scope_premise_1
    apply row_40
    exact witness_guard_1
  -- chapter_238_line_23: GL tag implication.
  have row_23 : (∀ (n : α), ((X n) → (gl_preorder N add n m))) := by
    intro n
    intro scope_premise_1
    have scoped_fact_2 := row_24 n scope_premise_1
    apply row_34
    exact scoped_fact_2
  -- chapter_238_line_22: GL tag expansion for integration.
  have row_22 : ((gl_implication41 X N add zero) ↔ (∀ (k : α), ((X k) → (gl_preorder N add zero k)))) := by
    exact Iff.rfl
  -- chapter_238_line_21: GL tag premise element.
  have row_21 : (∀ (k : α), ((X k) → (X k))) := by
    intro k
    intro scope_premise_1
    exact scope_premise_1
  -- chapter_238_line_20: GL tag implication.
  have row_20 : (∀ (k : α), ((X k) → (gl_existence0 N k f))) := by
    intro k
    intro scope_premise_1
    have scoped_fact_2 := row_21 k scope_premise_1
    apply row_47
    exact scoped_fact_2
  -- chapter_238_line_19: GL tag expansion.
  have row_19 : (∀ (k : α), ((X k) → (¬ (∀ (z : α), ((N z) → (¬ (f k z))))))) := by
    simpa only [gl_existence0] using (row_20)
  -- chapter_238_line_18: GL tag disintegration.
  have row_18 : (∀ (k : α), ((X k) → (∃ (z : α), (f k z)))) := by
    intro k
    intro scope_premise_1
    have scoped_fact_1 := row_19 k scope_premise_1
    have counterexample_exists : ∃ (z : α), ((N z) ∧ (f k z)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply scoped_fact_1
      intro z counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨z, counterexample_premise_0, counterexample_head⟩
    obtain ⟨z, scoped_witness_bundle⟩ := counterexample_exists
    exact ⟨z, scoped_witness_bundle.2⟩
  -- chapter_238_line_17: GL tag implication.
  have row_17 : (∀ (k : α), ((X k) → (Y k))) := by
    intro k
    intro scope_premise_1
    obtain ⟨z, witness_guard_1⟩ := row_18 k scope_premise_1
    apply row_40
    exact witness_guard_1
  -- chapter_238_line_16: GL tag implication.
  have row_16 : (∀ (k : α), ((X k) → (gl_preorder N add zero k))) := by
    intro k
    intro scope_premise_1
    have scoped_fact_2 := row_17 k scope_premise_1
    apply row_32
    exact scoped_fact_2
  -- chapter_238_line_15: GL tag expansion for integration.
  have row_15 : ((gl_implication43 N add zero m X) ↔ (∀ (x : α), ((gl_preorder N add zero x) → ((gl_preorder N add x m) → (X x))))) := by
    exact Iff.rfl
  -- chapter_238_line_14: GL tag premise element.
  have row_14 : (∀ (x : α), ((gl_preorder N add zero x) → ((gl_preorder N add x m) → (gl_preorder N add x m)))) := by
    intro x
    intro scope_premise_1
    intro scope_premise_2
    exact scope_premise_2
  -- chapter_238_line_13: GL tag premise element.
  have row_13 : (∀ (x : α), ((gl_preorder N add zero x) → ((gl_preorder N add x m) → (gl_preorder N add zero x)))) := by
    intro x
    intro scope_premise_1
    intro scope_premise_2
    exact scope_premise_1
  -- chapter_238_line_12: GL tag implication.
  have row_12 : (∀ (x : α), ((gl_preorder N add zero x) → ((gl_preorder N add x m) → (Y x)))) := by
    intro x
    intro scope_premise_1
    intro scope_premise_2
    have scoped_fact_2 := row_13 x scope_premise_1 scope_premise_2
    have scoped_fact_3 := row_14 x scope_premise_1 scope_premise_2
    apply row_36
    exact scoped_fact_2
    exact scoped_fact_3
  -- chapter_238_line_11: GL tag implication.
  have row_11 : (∀ (x : α), ((gl_preorder N add zero x) → ((gl_preorder N add x m) → (gl_existence0 N x f)))) := by
    intro x
    intro scope_premise_1
    intro scope_premise_2
    have scoped_fact_2 := row_12 x scope_premise_1 scope_premise_2
    apply row_42
    exact scoped_fact_2
  -- chapter_238_line_10: GL tag expansion.
  have row_10 : (∀ (x : α), ((gl_preorder N add zero x) → ((gl_preorder N add x m) → (¬ (∀ (y : α), ((N y) → (¬ (f x y)))))))) := by
    simpa only [gl_existence0] using (row_11)
  -- chapter_238_line_9: GL tag disintegration.
  have row_9 : (∀ (x : α), ((gl_preorder N add zero x) → ((gl_preorder N add x m) → (∃ (y : α), (f x y))))) := by
    intro x
    intro scope_premise_1
    intro scope_premise_2
    have scoped_fact_1 := row_10 x scope_premise_1 scope_premise_2
    have counterexample_exists : ∃ (y : α), ((N y) ∧ (f x y)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply scoped_fact_1
      intro y counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨y, counterexample_premise_0, counterexample_head⟩
    obtain ⟨y, scoped_witness_bundle⟩ := counterexample_exists
    exact ⟨y, scoped_witness_bundle.2⟩
  -- chapter_238_line_8: GL tag implication.
  have row_8 : (∀ (x : α), ((gl_preorder N add zero x) → ((gl_preorder N add x m) → (X x)))) := by
    intro x
    intro scope_premise_1
    intro scope_premise_2
    obtain ⟨y, witness_guard_1⟩ := row_9 x scope_premise_1 scope_premise_2
    apply row_49
    exact witness_guard_1
  -- chapter_238_line_7: GL tag expansion for integration.
  have row_7 : ((gl_interval N add zero m X) ↔ (((((gl_implication41 X N add zero) ∧ (gl_implication42 X N add m)) ∧ (gl_implication43 N add zero m X)) ∧ (N zero)) ∧ (N m))) := by
    exact Iff.rfl
  -- chapter_238_line_6_rule: GL tag reformulation for integration and.
  have row_6_rule : ((gl_implication41 X N add zero) → ((gl_implication42 X N add m) → ((gl_implication43 N add zero m X) → ((N zero) → ((N m) → (gl_interval N add zero m X)))))) := by
    intro integration_premise_1
    intro integration_premise_2
    intro integration_premise_3
    intro integration_premise_4
    intro integration_premise_5
    simp only [gl_interval]
    exact ⟨⟨⟨⟨integration_premise_1, integration_premise_2⟩, integration_premise_3⟩, integration_premise_4⟩, integration_premise_5⟩
  -- chapter_238_line_6: GL tag reformulation for integration and.
  have row_6 : (gl_implication44 X N add zero m) := by
    simpa only [gl_implication44] using row_6_rule
  -- chapter_238_line_5: GL tag expansion.
  have row_5 : ((gl_implication41 X N add zero) → ((gl_implication42 X N add m) → ((gl_implication43 N add zero m X) → ((N zero) → ((N m) → (gl_interval N add zero m X)))))) := by
    simpa only [gl_implication44] using (row_6)
  -- chapter_238_line_4: GL tag validity name.
  have row_4 : (gl_implication43 N add zero m X) := by
    simpa only [gl_implication43] using (row_8)
  -- chapter_238_line_3: GL tag validity name.
  have row_3 : (gl_implication42 X N add m) := by
    simpa only [gl_implication42] using (row_23)
  -- chapter_238_line_2: GL tag validity name.
  have row_2 : (gl_implication41 X N add zero) := by
    simpa only [gl_implication41] using (row_16)
  -- chapter_238_line_1: GL tag implication.
  have row_1 : (gl_interval N add zero m X) := by
    apply row_5
    exact row_2
    exact row_3
    exact row_4
    exact row_31
    exact row_30
  exact row_1

theorem gauss_source_149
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
  -- chapter_263_line_11: GL tag task formulation.
  have row_11 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_263_line_10: GL tag expansion.
  have row_10 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_11)
  -- chapter_263_line_9: GL tag disintegration.
  have row_9 : (succ zero one) := by
    exact row_10.1.1.2
  -- chapter_263_line_8: GL tag disintegration.
  have row_8 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_10.1.1.1
  -- chapter_263_line_7: GL tag task formulation.
  have row_7 : (gl_preorder N add n m) := by
    exact premise_1
  -- chapter_263_line_6: GL tag task formulation.
  have row_6 : (gl_preorder N add m k) := by
    exact premise_2
  -- chapter_263_line_5: GL tag expansion for integration.
  have row_5 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_263_line_4_rule: GL tag reformulation for integration and.
  have row_4_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_263_line_4: GL tag reformulation for integration and.
  have row_4 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_4_rule
  -- chapter_263_line_3: GL tag expansion.
  have row_3 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_4)
  -- chapter_263_line_2: GL tag implication.
  have row_2 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_3
    exact row_8
    exact row_9
  have rule_row_1 := peano_source_004 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_263_line_1: GL tag implication.
  have row_1 : (gl_preorder N add n k) := by
    apply rule_row_1
    exact row_7
    exact row_6
  exact row_1

theorem gauss_source_114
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
  -- chapter_224_line_40: GL tag task formulation.
  have row_40 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_224_line_39: GL tag expansion.
  have row_39 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_40)
  -- chapter_224_line_38: GL tag disintegration.
  have row_38 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_39.1.1.1
  -- chapter_224_line_37: GL tag expansion.
  have row_37 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_38)
  -- chapter_224_line_36: GL tag disintegration.
  have row_36 : (gl_fXY succ N N) := by
    exact row_37.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_224_line_35: GL tag expansion.
  have row_35 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_36)
  -- chapter_224_line_34: GL tag disintegration.
  have row_34 : (gl_implication0 succ N) := by
    exact row_35.1.1.1
  -- chapter_224_line_33: GL tag expansion.
  have row_33 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_34)
  -- chapter_224_line_32: GL tag disintegration.
  have row_32 : (N zero) := by
    exact row_37.1.1.1.1.1.1.1.1.1.1.1.1.1
  -- chapter_224_line_31: GL tag task formulation.
  have row_31 : (succ x y) := by
    exact premise_1
  -- chapter_224_line_30: GL tag task formulation.
  have row_30 : (gl_limitSet N add M x L) := by
    exact premise_2
  -- chapter_224_line_29: GL tag task formulation.
  have row_29 : (gl_interval N add zero y M) := by
    exact premise_3
  -- chapter_224_line_28: GL tag task formulation.
  have row_28 : (¬ (gl_interval N add zero x L)) := by
    exact reductio
  -- chapter_224_line_27: GL tag implication.
  have row_27 : (N x) := by
    apply row_33
    exact row_31
  -- chapter_224_line_26: GL tag expansion.
  have row_26 : (((((gl_implication41 M N add zero) ∧ (gl_implication42 M N add y)) ∧ (gl_implication43 N add zero y M)) ∧ (N zero)) ∧ (N y)) := by
    simpa only [gl_interval] using (row_29)
  -- chapter_224_line_25: GL tag disintegration.
  have row_25 : (gl_implication41 M N add zero) := by
    exact row_26.1.1.1.1
  -- chapter_224_line_24: GL tag expansion.
  have row_24 : (∀ («m̃» : α), ((M «m̃») → (gl_preorder N add zero «m̃»))) := by
    simpa only [gl_implication41] using (row_25)
  -- chapter_224_line_23: GL tag disintegration.
  have row_23 : (gl_implication43 N add zero y M) := by
    exact row_26.1.1.2
  -- chapter_224_line_22: GL tag expansion.
  have row_22 : (∀ («m̃» : α), ((gl_preorder N add zero «m̃») → ((gl_preorder N add «m̃» y) → (M «m̃»)))) := by
    simpa only [gl_implication43] using (row_23)
  -- chapter_224_line_21: GL tag expansion.
  have row_21 : (((gl_subset L M) ∧ (gl_implication42 L N add x)) ∧ (gl_implication79 M N add x L)) := by
    simpa only [gl_limitSet] using (row_30)
  -- chapter_224_line_20: GL tag disintegration.
  have row_20 : (gl_subset L M) := by
    exact row_21.1.1
  -- chapter_224_line_19: GL tag expansion.
  have row_19 : (∀ («x̃» : α), ((L «x̃») → (M «x̃»))) := by
    simpa only [gl_subset] using (row_20)
  -- chapter_224_line_18: GL tag disintegration.
  have row_18 : (gl_implication42 L N add x) := by
    exact row_21.1.2
  -- chapter_224_line_17: GL tag disintegration.
  have row_17 : (gl_implication79 M N add x L) := by
    exact row_21.2
  -- chapter_224_line_16: GL tag expansion.
  have row_16 : (∀ («ñ» : α), ((M «ñ») → ((gl_preorder N add «ñ» x) → (L «ñ»)))) := by
    simpa only [gl_implication79] using (row_17)
  -- chapter_224_line_15: GL tag implication composition.
  have row_15 : (∀ («m̃» : α), ((L «m̃») → (gl_preorder N add zero «m̃»))) := by
    have composition_source_1 := row_19
    have composition_source_2 := row_24
    intro composition_argument_1
    intro composition_premise_0
    exact composition_source_2 composition_argument_1 (composition_source_1 composition_argument_1 composition_premise_0)
  -- chapter_224_line_14: GL tag compilation.
  have row_14 : (gl_implication41 L N add zero) := by
    simpa only [gl_implication41] using (row_15)
  -- chapter_224_line_13: GL tag expansion.
  have row_13 : (¬ (((((gl_implication41 L N add zero) ∧ (gl_implication42 L N add x)) ∧ (gl_implication43 N add zero x L)) ∧ (N zero)) ∧ (N x))) := by
    simpa only [gl_interval] using (row_28)
  -- chapter_224_line_12: GL tag disintegration.
  have row_12 : ((gl_implication41 L N add zero) → ((gl_implication42 L N add x) → ((N zero) → ((N x) → (¬ (gl_implication43 N add zero x L)))))) := by
    classical
    intro projection_premise_1 projection_premise_2 projection_premise_3 projection_premise_4
    intro projection_counterexample
    exact (row_13) ⟨⟨⟨⟨projection_premise_1, projection_premise_2⟩, projection_counterexample⟩, projection_premise_3⟩, projection_premise_4⟩
  -- chapter_224_line_11: GL tag implication.
  have row_11 : (¬ (gl_implication43 N add zero x L)) := by
    apply row_12
    exact row_14
    exact row_18
    exact row_32
    exact row_27
  -- chapter_224_line_10: GL tag expansion.
  have row_10 : (¬ (∀ (z : α), ((gl_preorder N add zero z) → ((gl_preorder N add z x) → (L z))))) := by
    simpa only [gl_implication43] using (row_11)
  have exists_row_10 : ∃ (z : α), ((gl_preorder N add zero z) ∧ ((gl_preorder N add z x) ∧ (¬ (L z)))) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_10
      intro z counterexample_premise_0 counterexample_premise_1
      apply Classical.byContradiction
      intro counterexample_head
      exact no_counterexample ⟨z, counterexample_premise_0, counterexample_premise_1, counterexample_head⟩
  obtain ⟨z, witness_row_10⟩ := exists_row_10
  -- chapter_224_line_9: GL tag disintegration.
  have row_9 : (gl_preorder N add z x) := by
    exact witness_row_10.2.1
  -- chapter_224_line_8: GL tag disintegration.
  have row_8 : (gl_preorder N add zero z) := by
    exact witness_row_10.1
  -- chapter_224_line_7: GL tag disintegration.
  have row_7 : (¬ (L z)) := by
    exact witness_row_10.2.2
  -- chapter_224_line_6: GL tag anchor handling.
  have row_6 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact row_40
  -- chapter_224_line_5: GL tag theorem.
  have row_5 := gauss_source_113 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_224_line_4: GL tag implication.
  have row_4 : (gl_preorder N add z y) := by
    apply row_5
    exact row_31
    exact row_9
  -- chapter_224_line_3: GL tag implication.
  have row_3 : (M z) := by
    apply row_22
    exact row_8
    exact row_4
  -- chapter_224_line_2: GL tag implication.
  have row_2 : (L z) := by
    apply row_16
    exact row_3
    exact row_9
  -- chapter_224_line_1: GL tag contradiction.
  have row_1 : (gl_interval N add zero x L) := by
    exact False.elim (row_7 row_2)
  exact reductio row_1

theorem gauss_source_122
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
  -- chapter_232_line_95: GL tag task formulation.
  have row_95 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_232_line_94: GL tag expansion.
  have row_94 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_95)
  -- chapter_232_line_93: GL tag disintegration.
  have row_93 : (succ zero one) := by
    exact row_94.1.1.2
  -- chapter_232_line_92: GL tag disintegration.
  have row_92 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_94.1.1.1
  -- chapter_232_line_91: GL tag expansion.
  have row_91 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_92)
  -- chapter_232_line_90: GL tag disintegration.
  have row_90 : (gl_fXYZ add N N N) := by
    exact row_91.1.1.1.1.1.1.1.1.1.2
  -- chapter_232_line_89: GL tag expansion.
  have row_89 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_90)
  -- chapter_232_line_88: GL tag disintegration.
  have row_88 : (gl_implication19 N N add) := by
    exact row_89.2
  -- chapter_232_line_87: GL tag expansion.
  have row_87 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (∀ («c̃» : α), ((add «ã» «b̃» «c̃») → (∀ («d̃» : α), ((add «ã» «b̃» «d̃») → («c̃» = «d̃»))))))))) := by
    simpa only [gl_implication19] using (row_88)
  -- chapter_232_line_86: GL tag disintegration.
  have row_86 : (gl_implication18 N N N add) := by
    exact row_89.1.2
  -- chapter_232_line_85: GL tag expansion.
  have row_85 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_86)
  -- chapter_232_line_84: GL tag disintegration.
  have row_84 : (gl_implication21 N zero add) := by
    exact row_91.1.1.1.1.1.1.1.1.2
  -- chapter_232_line_83: GL tag expansion.
  have row_83 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_84)
  -- chapter_232_line_82: GL tag disintegration.
  have row_82 : (gl_implication22 N zero add) := by
    exact row_91.1.1.1.1.1.1.1.2
  -- chapter_232_line_81: GL tag expansion.
  have row_81 : (∀ («ã» : α) («c̃» : α), ((«ã» = «c̃») → ((N «ã») → ((N «c̃») → (add «ã» zero «c̃»))))) := by
    simpa only [gl_implication22] using (row_82)
  -- chapter_232_line_80: GL tag disintegration.
  have row_80 : (gl_implication23 N succ add) := by
    exact row_91.1.1.1.1.1.1.2
  -- chapter_232_line_79: GL tag expansion.
  have row_79 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («d̃» : α), ((add «ã» «ỹ» «d̃») → (succ «c̃» «d̃»))))))))) := by
    simpa only [gl_implication23] using (row_80)
  -- chapter_232_line_78: GL tag disintegration.
  have row_78 : (gl_implication9 N zero succ) := by
    exact row_91.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_232_line_77: GL tag expansion.
  have row_77 : (∀ («x̃» : α), ((N «x̃») → (¬ (succ «x̃» zero)))) := by
    simpa only [gl_implication9] using (row_78)
  -- chapter_232_line_76: GL tag task formulation.
  have row_76 : (succ x y) := by
    exact premise_1
  -- chapter_232_line_75: GL tag task formulation.
  have row_75 : (gl_limitSet N add M y L) := by
    exact premise_2
  -- chapter_232_line_74: GL tag task formulation.
  have row_74 : (gl_interval N add zero x L) := by
    exact premise_3
  -- chapter_232_line_73: GL tag task formulation.
  have row_73 : (gl_interval N add zero y M) := by
    exact reductio
  -- chapter_232_line_72: GL tag expansion.
  have row_72 : (((gl_subset L M) ∧ (gl_implication42 L N add y)) ∧ (gl_implication79 M N add y L)) := by
    simpa only [gl_limitSet] using (row_75)
  -- chapter_232_line_71: GL tag disintegration.
  have row_71 : (gl_implication42 L N add y) := by
    exact row_72.1.2
  -- chapter_232_line_70: GL tag expansion.
  have row_70 : (∀ («ñ» : α), ((L «ñ») → (gl_preorder N add «ñ» y))) := by
    simpa only [gl_implication42] using (row_71)
  -- chapter_232_line_69: GL tag disintegration.
  have row_69 : (gl_subset L M) := by
    exact row_72.1.1
  -- chapter_232_line_68: GL tag expansion.
  have row_68 : (∀ («x̃» : α), ((L «x̃») → (M «x̃»))) := by
    simpa only [gl_subset] using (row_69)
  -- chapter_232_line_67: GL tag disintegration.
  have row_67 : (gl_implication79 M N add y L) := by
    exact row_72.2
  -- chapter_232_line_66: GL tag expansion.
  have row_66 : (∀ («ñ» : α), ((M «ñ») → ((gl_preorder N add «ñ» y) → (L «ñ»)))) := by
    simpa only [gl_implication79] using (row_67)
  -- chapter_232_line_65: GL tag implication grouping.
  have row_65 : (∀ («ñ» : α), ((L «ñ») → (gl_and22 «ñ» M N add y))) := by
    have auxiliary_source_1 := row_68
    have auxiliary_source_2 := row_70
    intro auxiliary_argument_1
    intro auxiliary_premise
    exact ⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_premise)⟩
  -- chapter_232_line_64: GL tag theorem.
  have row_64 := gauss_source_121 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_232_line_63: GL tag implication.
  have row_63 : (M y) := by
    apply row_64
    exact row_73
  -- chapter_232_line_62: GL tag expansion.
  have row_62 : (((((gl_implication41 L N add zero) ∧ (gl_implication42 L N add x)) ∧ (gl_implication43 N add zero x L)) ∧ (N zero)) ∧ (N x)) := by
    simpa only [gl_interval] using (row_74)
  -- chapter_232_line_61: GL tag disintegration.
  have row_61 : (gl_implication42 L N add x) := by
    exact row_62.1.1.1.2
  -- chapter_232_line_60: GL tag expansion.
  have row_60 : (∀ («ñ» : α), ((L «ñ») → (gl_preorder N add «ñ» x))) := by
    simpa only [gl_implication42] using (row_61)
  -- chapter_232_line_59: GL tag disintegration.
  have row_59 : (N x) := by
    exact row_62.2
  -- chapter_232_line_58: GL tag expansion.
  have row_58 : (((((gl_implication41 M N add zero) ∧ (gl_implication42 M N add y)) ∧ (gl_implication43 N add zero y M)) ∧ (N zero)) ∧ (N y)) := by
    simpa only [gl_interval] using (row_73)
  -- chapter_232_line_57: GL tag disintegration.
  have row_57 : (gl_implication42 M N add y) := by
    exact row_58.1.1.1.2
  -- chapter_232_line_56: GL tag expansion.
  have row_56 : (∀ («ñ» : α), ((M «ñ») → (gl_preorder N add «ñ» y))) := by
    simpa only [gl_implication42] using (row_57)
  -- chapter_232_line_55: GL tag disintegration.
  have row_55 : (N zero) := by
    exact row_58.1.2
  -- chapter_232_line_54: GL tag disintegration.
  have row_54 : (N y) := by
    exact row_58.2
  -- chapter_232_line_53: GL tag expansion for integration.
  have row_53 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_232_line_52_rule: GL tag reformulation for integration and.
  have row_52_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_232_line_52: GL tag reformulation for integration and.
  have row_52 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_52_rule
  -- chapter_232_line_51: GL tag expansion.
  have row_51 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_52)
  -- chapter_232_line_50: GL tag implication.
  have row_50 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_51
    exact row_92
    exact row_93
  -- chapter_232_line_49: GL tag implication.
  have row_49 : (gl_preorder N add y y) := by
    apply row_56
    exact row_63
  -- chapter_232_line_48: GL tag variable copy.
  have row_48 : (y = y) := by
    rfl
  -- chapter_232_line_47: GL tag equality1.
  have row_47 : (gl_preorder N add y y) := by
    have equality_source := row_49
    have equality_step_1 := row_48
    revert equality_source
    revert equality_step_1
    generalize y = equality_name_1
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_232_line_46: GL tag equality1.
  have row_46 : (M y) := by
    have equality_source := row_63
    have equality_step_1 := row_48
    revert equality_source
    revert equality_step_1
    generalize y = equality_name_1
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_232_line_45: GL tag implication.
  have row_45 : (L y) := by
    apply row_66
    exact row_46
    exact row_47
  -- chapter_232_line_44: GL tag implication.
  have row_44 : (gl_preorder N add y x) := by
    apply row_60
    exact row_45
  -- chapter_232_line_43: GL tag symmetry of equality.
  have row_43 : (y = y) := by
    exact Eq.symm row_48
  -- chapter_232_line_42: GL tag equality1.
  have row_42 : (L y) := by
    have equality_source := row_45
    have equality_step_1 := row_43
    revert equality_source
    revert equality_step_1
    generalize y = equality_name_1
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_232_line_41: GL tag implication.
  have row_41 : (gl_preorder N add y x) := by
    apply row_60
    exact row_42
  -- chapter_232_line_40: GL tag implication.
  have row_40 : (gl_existence1 N x zero add) := by
    apply row_85
    exact row_59
    exact row_55
  -- chapter_232_line_39: GL tag expansion.
  have row_39 : (¬ (∀ (z : α), ((N z) → (¬ (add x zero z))))) := by
    simpa only [gl_existence1] using (row_40)
  have exists_row_39 : ∃ (z : α), ((N z) ∧ (add x zero z)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_39
      intro z counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨z, counterexample_premise_0, counterexample_head⟩
  obtain ⟨z, witness_row_39⟩ := exists_row_39
  -- chapter_232_line_38: GL tag disintegration.
  have row_38 : (add x zero z) := by
    exact witness_row_39.2
  -- chapter_232_line_37: GL tag expansion.
  have row_37 : (¬ (∀ (t : α), ((N t) → (¬ (add x zero t))))) := by
    simpa only [gl_existence1] using (row_40)
  have exists_row_37 : ∃ (t : α), ((N t) ∧ (add x zero t)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_37
      intro t counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨t, counterexample_premise_0, counterexample_head⟩
  obtain ⟨t, witness_row_37⟩ := exists_row_37
  -- chapter_232_line_36: GL tag disintegration.
  have row_36 : (add x zero t) := by
    exact witness_row_37.2
  -- chapter_232_line_35: GL tag implication.
  have row_35 : (t = z) := by
    apply row_87
    exact row_59
    exact row_55
    exact row_36
    exact row_38
  -- chapter_232_line_34: GL tag implication.
  have row_34 : (z = t) := by
    apply row_87
    exact row_59
    exact row_55
    exact row_38
    exact row_36
  -- chapter_232_line_33: GL tag implication.
  have row_33 : (x = t) := by
    apply row_83
    exact row_59
    exact row_36
  -- chapter_232_line_32: GL tag symmetry of equality.
  have row_32 : (t = x) := by
    exact Eq.symm row_33
  -- chapter_232_line_31: GL tag equality2.
  have row_31 : (z = x) := by
    exact Eq.trans row_34 row_32
  -- chapter_232_line_30: GL tag equality2.
  have row_30 : (x = z) := by
    exact Eq.trans row_33 row_35
  -- chapter_232_line_29: GL tag equality1.
  have row_29 : (gl_interval N add zero z L) := by
    have equality_source := row_74
    have equality_step_1 := row_30
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize z = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_232_line_28: GL tag implication.
  have row_28 : (L z) := by
    apply row_64
    exact row_29
  -- chapter_232_line_27: GL tag equality1.
  have row_27 : (L x) := by
    have equality_source := row_28
    have equality_step_1 := row_31
    revert equality_source
    revert equality_step_1
    generalize z = equality_name_1
    generalize x = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_232_line_26: GL tag implication.
  have row_26 : (gl_and22 x M N add y) := by
    apply row_65
    exact row_27
  -- chapter_232_line_25: GL tag expansion.
  have row_25 : ((M x) ∧ (gl_preorder N add x y)) := by
    simpa only [gl_and22] using (row_26)
  -- chapter_232_line_24: GL tag disintegration.
  have row_24 : (gl_preorder N add x y) := by
    exact row_25.2
  have rule_row_23 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_232_line_23: GL tag implication.
  have row_23 : (x = y) := by
    apply rule_row_23
    exact row_24
    exact row_41
  have rule_row_22 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_232_line_22: GL tag implication.
  have row_22 : (y = x) := by
    apply rule_row_22
    exact row_41
    exact row_24
  -- chapter_232_line_21: GL tag equality1.
  have row_21 : (succ y x) := by
    have equality_source := row_76
    have equality_step_1 := row_22
    have equality_step_2 := row_23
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
  -- chapter_232_line_20: GL tag equality1.
  have row_20 : (gl_preorder N add x y) := by
    have equality_source := row_24
    have equality_step_1 := row_48
    revert equality_source
    revert equality_step_1
    generalize y = equality_name_1
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  have rule_row_19 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_232_line_19: GL tag implication.
  have row_19 : (x = y) := by
    apply rule_row_19
    exact row_20
    exact row_44
  -- chapter_232_line_18: GL tag equality1.
  have row_18 : (gl_preorder N add z y) := by
    have equality_source := row_24
    have equality_step_1 := row_30
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize z = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_232_line_17: GL tag equality1.
  have row_17 : (gl_preorder N add y z) := by
    have equality_source := row_41
    have equality_step_1 := row_30
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize z = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  have rule_row_16 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_232_line_16: GL tag implication.
  have row_16 : (y = z) := by
    apply rule_row_16
    exact row_17
    exact row_18
  have rule_row_15 := peano_source_044 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_232_line_15: GL tag implication.
  have row_15 : (add x one y) := by
    apply rule_row_15
    exact row_76
  -- chapter_232_line_14: GL tag equality1.
  have row_14 : (add y one z) := by
    have equality_source := row_15
    have equality_step_1 := row_16
    have equality_step_2 := row_19
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize y = equality_name_1
    generalize z = equality_name_2
    generalize x = equality_name_3
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  have rule_row_13 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_232_line_13: GL tag implication.
  have row_13 : (z = y) := by
    apply rule_row_13
    exact row_18
    exact row_17
  -- chapter_232_line_12: GL tag equality1.
  have row_12 : (N y) := by
    have equality_source := row_54
    have equality_step_1 := row_48
    revert equality_source
    revert equality_step_1
    generalize y = equality_name_1
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_232_line_11: GL tag implication.
  have row_11 : (add y zero y) := by
    apply row_81
    exact row_48
    exact row_54
    exact row_12
  -- chapter_232_line_10: GL tag equality1.
  have row_10 : (add y zero y) := by
    have equality_source := row_11
    have equality_step_1 := row_43
    revert equality_source
    revert equality_step_1
    generalize y = equality_name_1
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_232_line_9: GL tag equality1.
  have row_9 : (add y zero x) := by
    have equality_source := row_10
    have equality_step_1 := row_22
    revert equality_source
    revert equality_step_1
    generalize y = equality_name_1
    generalize x = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  have rule_row_8 := peano_source_020 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_232_line_8: GL tag implication.
  have row_8 : (zero = y) := by
    apply rule_row_8
    exact row_21
    exact row_9
  -- chapter_232_line_7: GL tag implication.
  have row_7 : (add y zero y) := by
    apply row_81
    exact row_43
    exact row_12
    exact row_54
  -- chapter_232_line_6: GL tag implication.
  have row_6 : (succ y z) := by
    apply row_79
    exact row_55
    exact row_93
    exact row_7
    exact row_14
  -- chapter_232_line_5: GL tag symmetry of equality.
  have row_5 : (y = zero) := by
    exact Eq.symm row_8
  -- chapter_232_line_4: GL tag equality2.
  have row_4 : (z = zero) := by
    exact Eq.trans row_13 row_5
  -- chapter_232_line_3: GL tag equality1.
  have row_3 : (succ zero zero) := by
    have equality_source := row_6
    have equality_step_1 := row_5
    have equality_step_2 := row_4
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize y = equality_name_1
    generalize zero = equality_name_2
    generalize z = equality_name_3
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_232_line_2: GL tag implication.
  have row_2 : (¬ (succ zero zero)) := by
    apply row_77
    exact row_55
  -- chapter_232_line_1: GL tag contradiction.
  have row_1 : (¬ (gl_interval N add zero y M)) := by
    exact False.elim (row_2 row_3)
  exact row_1 reductio

theorem gauss_source_123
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
  -- chapter_233_line_72: GL tag task formulation.
  have row_72 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_233_line_71: GL tag expansion.
  have row_71 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_72)
  -- chapter_233_line_70: GL tag disintegration.
  have row_70 : (succ zero one) := by
    exact row_71.1.1.2
  -- chapter_233_line_69: GL tag disintegration.
  have row_69 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_71.1.1.1
  -- chapter_233_line_68: GL tag expansion.
  have row_68 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_69)
  -- chapter_233_line_67: GL tag disintegration.
  have row_67 : (gl_implication21 N zero add) := by
    exact row_68.1.1.1.1.1.1.1.1.2
  -- chapter_233_line_66: GL tag expansion.
  have row_66 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_67)
  -- chapter_233_line_65: GL tag disintegration.
  have row_65 : (gl_fXY succ N N) := by
    exact row_68.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_233_line_64: GL tag expansion.
  have row_64 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_65)
  -- chapter_233_line_63: GL tag disintegration.
  have row_63 : (gl_implication1 succ N) := by
    exact row_64.1.1.2
  -- chapter_233_line_62: GL tag expansion.
  have row_62 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_63)
  -- chapter_233_line_61: GL tag disintegration.
  have row_61 : (gl_implication0 succ N) := by
    exact row_64.1.1.1
  -- chapter_233_line_60: GL tag expansion.
  have row_60 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_61)
  -- chapter_233_line_59: GL tag disintegration.
  have row_59 : (gl_fXYZ add N N N) := by
    exact row_68.1.1.1.1.1.1.1.1.1.2
  -- chapter_233_line_58: GL tag expansion.
  have row_58 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_59)
  -- chapter_233_line_57: GL tag disintegration.
  have row_57 : (gl_implication18 N N N add) := by
    exact row_58.1.2
  -- chapter_233_line_56: GL tag expansion.
  have row_56 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_57)
  -- chapter_233_line_55: GL tag disintegration.
  have row_55 : (gl_implication23 N succ add) := by
    exact row_68.1.1.1.1.1.1.2
  -- chapter_233_line_54: GL tag expansion.
  have row_54 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («d̃» : α), ((add «ã» «ỹ» «d̃») → (succ «c̃» «d̃»))))))))) := by
    simpa only [gl_implication23] using (row_55)
  -- chapter_233_line_53: GL tag disintegration.
  have row_53 : (gl_implication9 N zero succ) := by
    exact row_68.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_233_line_52: GL tag expansion.
  have row_52 : (∀ («x̃» : α), ((N «x̃») → (¬ (succ «x̃» zero)))) := by
    simpa only [gl_implication9] using (row_53)
  -- chapter_233_line_51: GL tag task formulation.
  have row_51 : (succ x y) := by
    exact premise_1
  -- chapter_233_line_50: GL tag task formulation.
  have row_50 : (gl_limitSet N add M one L) := by
    exact premise_2
  -- chapter_233_line_49: GL tag task formulation.
  have row_49 : (gl_interval N add zero y L) := by
    exact premise_3
  -- chapter_233_line_48: GL tag task formulation.
  have row_48 : (gl_interval N add zero x M) := by
    exact reductio
  -- chapter_233_line_47: GL tag expansion.
  have row_47 : (((((gl_implication41 M N add zero) ∧ (gl_implication42 M N add x)) ∧ (gl_implication43 N add zero x M)) ∧ (N zero)) ∧ (N x)) := by
    simpa only [gl_interval] using (row_48)
  -- chapter_233_line_46: GL tag disintegration.
  have row_46 : (N zero) := by
    exact row_47.1.2
  -- chapter_233_line_45: GL tag disintegration.
  have row_45 : (N x) := by
    exact row_47.2
  -- chapter_233_line_44: GL tag disintegration.
  have row_44 : (gl_implication42 M N add x) := by
    exact row_47.1.1.1.2
  -- chapter_233_line_43: GL tag expansion.
  have row_43 : (∀ («ñ» : α), ((M «ñ») → (gl_preorder N add «ñ» x))) := by
    simpa only [gl_implication42] using (row_44)
  -- chapter_233_line_42: GL tag implication.
  have row_42 : (¬ (succ zero zero)) := by
    apply row_52
    exact row_46
  -- chapter_233_line_41: GL tag implication.
  have row_41 : (gl_existence1 N x zero add) := by
    apply row_56
    exact row_45
    exact row_46
  -- chapter_233_line_40: GL tag expansion.
  have row_40 : (¬ (∀ (z : α), ((N z) → (¬ (add x zero z))))) := by
    simpa only [gl_existence1] using (row_41)
  have exists_row_40 : ∃ (z : α), ((N z) ∧ (add x zero z)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_40
      intro z counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨z, counterexample_premise_0, counterexample_head⟩
  obtain ⟨z, witness_row_40⟩ := exists_row_40
  -- chapter_233_line_39: GL tag disintegration.
  have row_39 : (add x zero z) := by
    exact witness_row_40.2
  -- chapter_233_line_38: GL tag implication.
  have row_38 : (x = z) := by
    apply row_66
    exact row_45
    exact row_39
  -- chapter_233_line_37: GL tag expansion.
  have row_37 : (((gl_subset L M) ∧ (gl_implication42 L N add one)) ∧ (gl_implication79 M N add one L)) := by
    simpa only [gl_limitSet] using (row_50)
  -- chapter_233_line_36: GL tag disintegration.
  have row_36 : (gl_subset L M) := by
    exact row_37.1.1
  -- chapter_233_line_35: GL tag expansion.
  have row_35 : (∀ («x̃» : α), ((L «x̃») → (M «x̃»))) := by
    simpa only [gl_subset] using (row_36)
  -- chapter_233_line_34: GL tag theorem.
  have row_34 := gauss_source_121 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_233_line_33: GL tag implication.
  have row_33 : (L y) := by
    apply row_34
    exact row_49
  -- chapter_233_line_32: GL tag implication.
  have row_32 : (M y) := by
    apply row_35
    exact row_33
  -- chapter_233_line_31: GL tag implication.
  have row_31 : (gl_preorder N add y x) := by
    apply row_43
    exact row_32
  -- chapter_233_line_30: GL tag equality1.
  have row_30 : (gl_preorder N add y z) := by
    have equality_source := row_31
    have equality_step_1 := row_38
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize z = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_233_line_29: GL tag expansion for integration.
  have row_29 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_233_line_28_rule: GL tag reformulation for integration and.
  have row_28_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_233_line_28: GL tag reformulation for integration and.
  have row_28 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_28_rule
  -- chapter_233_line_27: GL tag expansion.
  have row_27 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_28)
  -- chapter_233_line_26: GL tag implication.
  have row_26 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_27
    exact row_69
    exact row_70
  have rule_row_25 := peano_source_044 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_233_line_25: GL tag implication.
  have row_25 : (add x one y) := by
    apply rule_row_25
    exact row_51
  -- chapter_233_line_24: GL tag implication grouping.
  have row_24 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (gl_and20 «x̃» N «ỹ» N))) := by
    have auxiliary_source_1 := row_60
    have auxiliary_source_2 := row_62
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_premise
    exact ⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise)⟩
  -- chapter_233_line_23: GL tag implication.
  have row_23 : (gl_and20 zero N one N) := by
    apply row_24
    exact row_70
  -- chapter_233_line_22: GL tag expansion.
  have row_22 : ((N zero) ∧ (N one)) := by
    simpa only [gl_and20] using (row_23)
  -- chapter_233_line_21: GL tag disintegration.
  have row_21 : (N one) := by
    exact row_22.2
  -- chapter_233_line_20: GL tag expansion for integration.
  have row_20 : ((gl_preorder N add x y) ↔ (¬ (∀ (c : α), ((N c) → (¬ (add x c y)))))) := by
    exact Iff.rfl
  -- chapter_233_line_19_rule: GL tag reformulation for integration >[bound].
  have row_19_rule : (∀ (cr19_1 : α), ((N cr19_1) → ((add x cr19_1 y) → (gl_preorder N add x y)))) := by
    intro cr19_1
    intro integration_premise_1
    intro integration_premise_2
    apply (row_20).2
    intro universal_counterexample
    exact universal_counterexample cr19_1 integration_premise_1 integration_premise_2
  -- chapter_233_line_19: GL tag reformulation for integration >[bound].
  have row_19 : (gl_implication39 N x y add) := by
    simpa only [gl_implication39] using row_19_rule
  -- chapter_233_line_18: GL tag expansion.
  have row_18 : (∀ (b : α), ((N b) → ((add x b y) → (gl_preorder N add x y)))) := by
    simpa only [gl_implication39] using (row_19)
  -- chapter_233_line_17: GL tag implication.
  have row_17 : (gl_preorder N add x y) := by
    apply row_18
    exact row_21
    exact row_25
  have rule_row_16 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_233_line_16: GL tag implication.
  have row_16 : (y = x) := by
    apply rule_row_16
    exact row_31
    exact row_17
  have rule_row_15 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_233_line_15: GL tag implication.
  have row_15 : (x = y) := by
    apply rule_row_15
    exact row_17
    exact row_31
  -- chapter_233_line_14: GL tag equality1.
  have row_14 : (succ y x) := by
    have equality_source := row_51
    have equality_step_1 := row_16
    have equality_step_2 := row_15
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
  -- chapter_233_line_13: GL tag equality1.
  have row_13 : (gl_preorder N add z y) := by
    have equality_source := row_17
    have equality_step_1 := row_38
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize z = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  have rule_row_12 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_233_line_12: GL tag implication.
  have row_12 : (y = z) := by
    apply rule_row_12
    exact row_30
    exact row_13
  -- chapter_233_line_11: GL tag equality1.
  have row_11 : (add y one z) := by
    have equality_source := row_25
    have equality_step_1 := row_12
    have equality_step_2 := row_15
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize y = equality_name_1
    generalize z = equality_name_2
    generalize x = equality_name_3
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_233_line_10: GL tag symmetry of equality.
  have row_10 : (z = x) := by
    exact Eq.symm row_38
  -- chapter_233_line_9: GL tag equality1.
  have row_9 : (add y zero x) := by
    have equality_source := row_39
    have equality_step_1 := row_15
    have equality_step_2 := row_10
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize x = equality_name_1
    generalize y = equality_name_2
    generalize z = equality_name_3
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_233_line_8: GL tag implication.
  have row_8 : (succ x z) := by
    apply row_54
    exact row_46
    exact row_70
    exact row_9
    exact row_11
  have rule_row_7 := peano_source_020 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_233_line_7: GL tag implication.
  have row_7 : (zero = y) := by
    apply rule_row_7
    exact row_14
    exact row_9
  -- chapter_233_line_6: GL tag symmetry of equality.
  have row_6 : (y = zero) := by
    exact Eq.symm row_7
  have rule_row_5 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_233_line_5: GL tag implication.
  have row_5 : (z = y) := by
    apply rule_row_5
    exact row_13
    exact row_30
  -- chapter_233_line_4: GL tag equality2.
  have row_4 : (z = zero) := by
    exact Eq.trans row_5 row_6
  -- chapter_233_line_3: GL tag equality2.
  have row_3 : (x = zero) := by
    exact Eq.trans row_15 row_6
  -- chapter_233_line_2: GL tag equality1.
  have row_2 : (succ zero zero) := by
    have equality_source := row_8
    have equality_step_1 := row_3
    have equality_step_2 := row_4
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize x = equality_name_1
    generalize zero = equality_name_2
    generalize z = equality_name_3
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_233_line_1: GL tag contradiction.
  have row_1 : (¬ (gl_interval N add zero x M)) := by
    exact False.elim (row_42 row_2)
  exact row_1 reductio

theorem gauss_source_124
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
  -- chapter_234_line_72: GL tag task formulation.
  have row_72 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_234_line_71: GL tag expansion.
  have row_71 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_72)
  -- chapter_234_line_70: GL tag disintegration.
  have row_70 : (succ zero one) := by
    exact row_71.1.1.2
  -- chapter_234_line_69: GL tag disintegration.
  have row_69 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_71.1.1.1
  -- chapter_234_line_68: GL tag expansion.
  have row_68 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_69)
  -- chapter_234_line_67: GL tag disintegration.
  have row_67 : (gl_implication21 N zero add) := by
    exact row_68.1.1.1.1.1.1.1.1.2
  -- chapter_234_line_66: GL tag expansion.
  have row_66 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_67)
  -- chapter_234_line_65: GL tag disintegration.
  have row_65 : (gl_fXY succ N N) := by
    exact row_68.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_234_line_64: GL tag expansion.
  have row_64 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_65)
  -- chapter_234_line_63: GL tag disintegration.
  have row_63 : (gl_implication1 succ N) := by
    exact row_64.1.1.2
  -- chapter_234_line_62: GL tag expansion.
  have row_62 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_63)
  -- chapter_234_line_61: GL tag disintegration.
  have row_61 : (gl_implication0 succ N) := by
    exact row_64.1.1.1
  -- chapter_234_line_60: GL tag expansion.
  have row_60 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_61)
  -- chapter_234_line_59: GL tag disintegration.
  have row_59 : (gl_fXYZ add N N N) := by
    exact row_68.1.1.1.1.1.1.1.1.1.2
  -- chapter_234_line_58: GL tag expansion.
  have row_58 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_59)
  -- chapter_234_line_57: GL tag disintegration.
  have row_57 : (gl_implication18 N N N add) := by
    exact row_58.1.2
  -- chapter_234_line_56: GL tag expansion.
  have row_56 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_57)
  -- chapter_234_line_55: GL tag disintegration.
  have row_55 : (gl_implication23 N succ add) := by
    exact row_68.1.1.1.1.1.1.2
  -- chapter_234_line_54: GL tag expansion.
  have row_54 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («d̃» : α), ((add «ã» «ỹ» «d̃») → (succ «c̃» «d̃»))))))))) := by
    simpa only [gl_implication23] using (row_55)
  -- chapter_234_line_53: GL tag disintegration.
  have row_53 : (gl_implication9 N zero succ) := by
    exact row_68.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_234_line_52: GL tag expansion.
  have row_52 : (∀ («x̃» : α), ((N «x̃») → (¬ (succ «x̃» zero)))) := by
    simpa only [gl_implication9] using (row_53)
  -- chapter_234_line_51: GL tag task formulation.
  have row_51 : (succ x y) := by
    exact premise_1
  -- chapter_234_line_50: GL tag task formulation.
  have row_50 : (gl_limitSet N add M two L) := by
    exact premise_2
  -- chapter_234_line_49: GL tag task formulation.
  have row_49 : (gl_interval N add zero y L) := by
    exact premise_3
  -- chapter_234_line_48: GL tag task formulation.
  have row_48 : (gl_interval N add zero x M) := by
    exact reductio
  -- chapter_234_line_47: GL tag expansion.
  have row_47 : (((((gl_implication41 M N add zero) ∧ (gl_implication42 M N add x)) ∧ (gl_implication43 N add zero x M)) ∧ (N zero)) ∧ (N x)) := by
    simpa only [gl_interval] using (row_48)
  -- chapter_234_line_46: GL tag disintegration.
  have row_46 : (N zero) := by
    exact row_47.1.2
  -- chapter_234_line_45: GL tag disintegration.
  have row_45 : (N x) := by
    exact row_47.2
  -- chapter_234_line_44: GL tag disintegration.
  have row_44 : (gl_implication42 M N add x) := by
    exact row_47.1.1.1.2
  -- chapter_234_line_43: GL tag expansion.
  have row_43 : (∀ («ñ» : α), ((M «ñ») → (gl_preorder N add «ñ» x))) := by
    simpa only [gl_implication42] using (row_44)
  -- chapter_234_line_42: GL tag implication.
  have row_42 : (¬ (succ zero zero)) := by
    apply row_52
    exact row_46
  -- chapter_234_line_41: GL tag implication.
  have row_41 : (gl_existence1 N x zero add) := by
    apply row_56
    exact row_45
    exact row_46
  -- chapter_234_line_40: GL tag expansion.
  have row_40 : (¬ (∀ (z : α), ((N z) → (¬ (add x zero z))))) := by
    simpa only [gl_existence1] using (row_41)
  have exists_row_40 : ∃ (z : α), ((N z) ∧ (add x zero z)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_40
      intro z counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨z, counterexample_premise_0, counterexample_head⟩
  obtain ⟨z, witness_row_40⟩ := exists_row_40
  -- chapter_234_line_39: GL tag disintegration.
  have row_39 : (add x zero z) := by
    exact witness_row_40.2
  -- chapter_234_line_38: GL tag implication.
  have row_38 : (x = z) := by
    apply row_66
    exact row_45
    exact row_39
  -- chapter_234_line_37: GL tag expansion.
  have row_37 : (((gl_subset L M) ∧ (gl_implication42 L N add two)) ∧ (gl_implication79 M N add two L)) := by
    simpa only [gl_limitSet] using (row_50)
  -- chapter_234_line_36: GL tag disintegration.
  have row_36 : (gl_subset L M) := by
    exact row_37.1.1
  -- chapter_234_line_35: GL tag expansion.
  have row_35 : (∀ («x̃» : α), ((L «x̃») → (M «x̃»))) := by
    simpa only [gl_subset] using (row_36)
  -- chapter_234_line_34: GL tag theorem.
  have row_34 := gauss_source_121 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_234_line_33: GL tag implication.
  have row_33 : (L y) := by
    apply row_34
    exact row_49
  -- chapter_234_line_32: GL tag implication.
  have row_32 : (M y) := by
    apply row_35
    exact row_33
  -- chapter_234_line_31: GL tag implication.
  have row_31 : (gl_preorder N add y x) := by
    apply row_43
    exact row_32
  -- chapter_234_line_30: GL tag equality1.
  have row_30 : (gl_preorder N add y z) := by
    have equality_source := row_31
    have equality_step_1 := row_38
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize z = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_234_line_29: GL tag expansion for integration.
  have row_29 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_234_line_28_rule: GL tag reformulation for integration and.
  have row_28_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_234_line_28: GL tag reformulation for integration and.
  have row_28 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_28_rule
  -- chapter_234_line_27: GL tag expansion.
  have row_27 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_28)
  -- chapter_234_line_26: GL tag implication.
  have row_26 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_27
    exact row_69
    exact row_70
  have rule_row_25 := peano_source_044 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_234_line_25: GL tag implication.
  have row_25 : (add x one y) := by
    apply rule_row_25
    exact row_51
  -- chapter_234_line_24: GL tag implication grouping.
  have row_24 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (gl_and20 «x̃» N «ỹ» N))) := by
    have auxiliary_source_1 := row_60
    have auxiliary_source_2 := row_62
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_premise
    exact ⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise)⟩
  -- chapter_234_line_23: GL tag implication.
  have row_23 : (gl_and20 zero N one N) := by
    apply row_24
    exact row_70
  -- chapter_234_line_22: GL tag expansion.
  have row_22 : ((N zero) ∧ (N one)) := by
    simpa only [gl_and20] using (row_23)
  -- chapter_234_line_21: GL tag disintegration.
  have row_21 : (N one) := by
    exact row_22.2
  -- chapter_234_line_20: GL tag expansion for integration.
  have row_20 : ((gl_preorder N add x y) ↔ (¬ (∀ (c : α), ((N c) → (¬ (add x c y)))))) := by
    exact Iff.rfl
  -- chapter_234_line_19_rule: GL tag reformulation for integration >[bound].
  have row_19_rule : (∀ (cr19_1 : α), ((N cr19_1) → ((add x cr19_1 y) → (gl_preorder N add x y)))) := by
    intro cr19_1
    intro integration_premise_1
    intro integration_premise_2
    apply (row_20).2
    intro universal_counterexample
    exact universal_counterexample cr19_1 integration_premise_1 integration_premise_2
  -- chapter_234_line_19: GL tag reformulation for integration >[bound].
  have row_19 : (gl_implication39 N x y add) := by
    simpa only [gl_implication39] using row_19_rule
  -- chapter_234_line_18: GL tag expansion.
  have row_18 : (∀ (b : α), ((N b) → ((add x b y) → (gl_preorder N add x y)))) := by
    simpa only [gl_implication39] using (row_19)
  -- chapter_234_line_17: GL tag implication.
  have row_17 : (gl_preorder N add x y) := by
    apply row_18
    exact row_21
    exact row_25
  have rule_row_16 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_234_line_16: GL tag implication.
  have row_16 : (y = x) := by
    apply rule_row_16
    exact row_31
    exact row_17
  have rule_row_15 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_234_line_15: GL tag implication.
  have row_15 : (x = y) := by
    apply rule_row_15
    exact row_17
    exact row_31
  -- chapter_234_line_14: GL tag equality1.
  have row_14 : (succ y x) := by
    have equality_source := row_51
    have equality_step_1 := row_16
    have equality_step_2 := row_15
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
  -- chapter_234_line_13: GL tag equality1.
  have row_13 : (gl_preorder N add z y) := by
    have equality_source := row_17
    have equality_step_1 := row_38
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize z = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  have rule_row_12 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_234_line_12: GL tag implication.
  have row_12 : (y = z) := by
    apply rule_row_12
    exact row_30
    exact row_13
  -- chapter_234_line_11: GL tag equality1.
  have row_11 : (add y one z) := by
    have equality_source := row_25
    have equality_step_1 := row_12
    have equality_step_2 := row_15
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize y = equality_name_1
    generalize z = equality_name_2
    generalize x = equality_name_3
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_234_line_10: GL tag symmetry of equality.
  have row_10 : (z = x) := by
    exact Eq.symm row_38
  -- chapter_234_line_9: GL tag equality1.
  have row_9 : (add y zero x) := by
    have equality_source := row_39
    have equality_step_1 := row_15
    have equality_step_2 := row_10
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize x = equality_name_1
    generalize y = equality_name_2
    generalize z = equality_name_3
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_234_line_8: GL tag implication.
  have row_8 : (succ x z) := by
    apply row_54
    exact row_46
    exact row_70
    exact row_9
    exact row_11
  have rule_row_7 := peano_source_020 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_234_line_7: GL tag implication.
  have row_7 : (zero = y) := by
    apply rule_row_7
    exact row_14
    exact row_9
  -- chapter_234_line_6: GL tag symmetry of equality.
  have row_6 : (y = zero) := by
    exact Eq.symm row_7
  have rule_row_5 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_234_line_5: GL tag implication.
  have row_5 : (z = y) := by
    apply rule_row_5
    exact row_13
    exact row_30
  -- chapter_234_line_4: GL tag equality2.
  have row_4 : (z = zero) := by
    exact Eq.trans row_5 row_6
  -- chapter_234_line_3: GL tag equality2.
  have row_3 : (x = zero) := by
    exact Eq.trans row_15 row_6
  -- chapter_234_line_2: GL tag equality1.
  have row_2 : (succ zero zero) := by
    have equality_source := row_8
    have equality_step_1 := row_3
    have equality_step_2 := row_4
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize x = equality_name_1
    generalize zero = equality_name_2
    generalize z = equality_name_3
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_234_line_1: GL tag contradiction.
  have row_1 : (¬ (gl_interval N add zero x M)) := by
    exact False.elim (row_42 row_2)
  exact row_1 reductio

theorem gauss_source_127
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
    : (∀ (x : α) (y : α), ((succ x y) → (∀ (f : GLBinaryRelation α), ((gl_sequence N add zero x f) → (¬ (gl_sequence N add zero y f)))))) := by
  intro x
  intro y
  intro premise_1
  intro f
  intro premise_2
  intro reductio
  -- chapter_239_line_93: GL tag task formulation.
  have row_93 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_239_line_92: GL tag expansion.
  have row_92 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_93)
  -- chapter_239_line_91: GL tag disintegration.
  have row_91 : (succ zero one) := by
    exact row_92.1.1.2
  -- chapter_239_line_90: GL tag disintegration.
  have row_90 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_92.1.1.1
  -- chapter_239_line_89: GL tag expansion.
  have row_89 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_90)
  -- chapter_239_line_88: GL tag disintegration.
  have row_88 : (gl_fXY succ N N) := by
    exact row_89.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_239_line_87: GL tag expansion.
  have row_87 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_88)
  -- chapter_239_line_86: GL tag disintegration.
  have row_86 : (gl_implication1 succ N) := by
    exact row_87.1.1.2
  -- chapter_239_line_85: GL tag expansion.
  have row_85 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_86)
  -- chapter_239_line_84: GL tag disintegration.
  have row_84 : (gl_implication0 succ N) := by
    exact row_87.1.1.1
  -- chapter_239_line_83: GL tag expansion.
  have row_83 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_84)
  -- chapter_239_line_82: GL tag disintegration.
  have row_82 : (gl_fXYZ add N N N) := by
    exact row_89.1.1.1.1.1.1.1.1.1.2
  -- chapter_239_line_81: GL tag expansion.
  have row_81 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_82)
  -- chapter_239_line_80: GL tag disintegration.
  have row_80 : (gl_implication19 N N add) := by
    exact row_81.2
  -- chapter_239_line_79: GL tag expansion.
  have row_79 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (∀ («c̃» : α), ((add «ã» «b̃» «c̃») → (∀ («d̃» : α), ((add «ã» «b̃» «d̃») → («c̃» = «d̃»))))))))) := by
    simpa only [gl_implication19] using (row_80)
  -- chapter_239_line_78: GL tag disintegration.
  have row_78 : (gl_implication18 N N N add) := by
    exact row_81.1.2
  -- chapter_239_line_77: GL tag expansion.
  have row_77 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_78)
  -- chapter_239_line_76: GL tag disintegration.
  have row_76 : (gl_implication21 N zero add) := by
    exact row_89.1.1.1.1.1.1.1.1.2
  -- chapter_239_line_75: GL tag expansion.
  have row_75 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_76)
  -- chapter_239_line_74: GL tag disintegration.
  have row_74 : (gl_implication22 N zero add) := by
    exact row_89.1.1.1.1.1.1.1.2
  -- chapter_239_line_73: GL tag expansion.
  have row_73 : (∀ («ã» : α) («c̃» : α), ((«ã» = «c̃») → ((N «ã») → ((N «c̃») → (add «ã» zero «c̃»))))) := by
    simpa only [gl_implication22] using (row_74)
  -- chapter_239_line_72: GL tag disintegration.
  have row_72 : (gl_implication23 N succ add) := by
    exact row_89.1.1.1.1.1.1.2
  -- chapter_239_line_71: GL tag expansion.
  have row_71 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («d̃» : α), ((add «ã» «ỹ» «d̃») → (succ «c̃» «d̃»))))))))) := by
    simpa only [gl_implication23] using (row_72)
  -- chapter_239_line_70: GL tag disintegration.
  have row_70 : (gl_implication9 N zero succ) := by
    exact row_89.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_239_line_69: GL tag expansion.
  have row_69 : (∀ («x̃» : α), ((N «x̃») → (¬ (succ «x̃» zero)))) := by
    simpa only [gl_implication9] using (row_70)
  -- chapter_239_line_68: GL tag task formulation.
  have row_68 : (succ x y) := by
    exact premise_1
  -- chapter_239_line_67: GL tag task formulation.
  have row_67 : (gl_sequence N add zero x f) := by
    exact premise_2
  -- chapter_239_line_66: GL tag task formulation.
  have row_66 : (gl_sequence N add zero y f) := by
    exact reductio
  -- chapter_239_line_65: GL tag expansion.
  have row_65 : (¬ (∀ (Y : GLSet α), ((gl_interval N add zero x Y) → (¬ (gl_fXY f Y N))))) := by
    simpa only [gl_sequence] using (row_67)
  have exists_row_65 : ∃ (Y : GLSet α), ((gl_interval N add zero x Y) ∧ (gl_fXY f Y N)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_65
      intro Y counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨Y, counterexample_premise_0, counterexample_head⟩
  obtain ⟨Y, witness_row_65⟩ := exists_row_65
  -- chapter_239_line_64: GL tag disintegration.
  have row_64 : (gl_interval N add zero x Y) := by
    exact witness_row_65.1
  -- chapter_239_line_63: GL tag expansion.
  have row_63 : (((((gl_implication41 Y N add zero) ∧ (gl_implication42 Y N add x)) ∧ (gl_implication43 N add zero x Y)) ∧ (N zero)) ∧ (N x)) := by
    simpa only [gl_interval] using (row_64)
  -- chapter_239_line_62: GL tag disintegration.
  have row_62 : (N x) := by
    exact row_63.2
  -- chapter_239_line_61: GL tag expansion.
  have row_61 : (¬ (∀ (X : GLSet α), ((gl_interval N add zero y X) → (¬ (gl_fXY f X N))))) := by
    simpa only [gl_sequence] using (row_66)
  have exists_row_61 : ∃ (X : GLSet α), ((gl_interval N add zero y X) ∧ (gl_fXY f X N)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_61
      intro X counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨X, counterexample_premise_0, counterexample_head⟩
  obtain ⟨X, witness_row_61⟩ := exists_row_61
  -- chapter_239_line_60: GL tag disintegration.
  have row_60 : (gl_fXY f X N) := by
    exact witness_row_61.2
  -- chapter_239_line_59: GL tag disintegration.
  have row_59 : (gl_interval N add zero y X) := by
    exact witness_row_61.1
  -- chapter_239_line_58: GL tag expansion.
  have row_58 : (((((gl_implication41 X N add zero) ∧ (gl_implication42 X N add y)) ∧ (gl_implication43 N add zero y X)) ∧ (N zero)) ∧ (N y)) := by
    simpa only [gl_interval] using (row_59)
  -- chapter_239_line_57: GL tag disintegration.
  have row_57 : (N zero) := by
    exact row_58.1.2
  -- chapter_239_line_56: GL tag disintegration.
  have row_56 : (N y) := by
    exact row_58.2
  -- chapter_239_line_55: GL tag theorem.
  have row_55 := gauss_source_126 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_239_line_54: GL tag implication.
  have row_54 : (gl_interval N add zero x X) := by
    apply row_55
    exact row_60
    exact row_67
  -- chapter_239_line_53: GL tag expansion.
  have row_53 : (((((gl_implication41 X N add zero) ∧ (gl_implication42 X N add x)) ∧ (gl_implication43 N add zero x X)) ∧ (N zero)) ∧ (N x)) := by
    simpa only [gl_interval] using (row_54)
  -- chapter_239_line_52: GL tag disintegration.
  have row_52 : (gl_implication42 X N add x) := by
    exact row_53.1.1.1.2
  -- chapter_239_line_51: GL tag expansion.
  have row_51 : (∀ («ñ» : α), ((X «ñ») → (gl_preorder N add «ñ» x))) := by
    simpa only [gl_implication42] using (row_52)
  -- chapter_239_line_50: GL tag implication.
  have row_50 : (¬ (succ zero zero)) := by
    apply row_69
    exact row_57
  -- chapter_239_line_49: GL tag implication.
  have row_49 : (gl_existence1 N x zero add) := by
    apply row_77
    exact row_62
    exact row_57
  -- chapter_239_line_48: GL tag theorem.
  have row_48 := gauss_source_121 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_239_line_47: GL tag implication.
  have row_47 : (X y) := by
    apply row_48
    exact row_59
  -- chapter_239_line_46: GL tag implication.
  have row_46 : (gl_preorder N add y x) := by
    apply row_51
    exact row_47
  -- chapter_239_line_45: GL tag variable copy.
  have row_45 : (y = y) := by
    rfl
  -- chapter_239_line_44: GL tag equality1.
  have row_44 : (X y) := by
    have equality_source := row_47
    have equality_step_1 := row_45
    revert equality_source
    revert equality_step_1
    generalize y = equality_name_1
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_239_line_43: GL tag implication.
  have row_43 : (gl_preorder N add y x) := by
    apply row_51
    exact row_44
  -- chapter_239_line_42: GL tag expansion for integration.
  have row_42 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_239_line_41_rule: GL tag reformulation for integration and.
  have row_41_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_239_line_41: GL tag reformulation for integration and.
  have row_41 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_41_rule
  -- chapter_239_line_40: GL tag expansion.
  have row_40 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_41)
  -- chapter_239_line_39: GL tag implication.
  have row_39 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_40
    exact row_90
    exact row_91
  have rule_row_38 := peano_source_044 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_239_line_38: GL tag implication.
  have row_38 : (add x one y) := by
    apply rule_row_38
    exact row_68
  -- chapter_239_line_37: GL tag implication grouping.
  have row_37 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (gl_and20 «x̃» N «ỹ» N))) := by
    have auxiliary_source_1 := row_83
    have auxiliary_source_2 := row_85
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_premise
    exact ⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise)⟩
  -- chapter_239_line_36: GL tag implication.
  have row_36 : (gl_and20 zero N one N) := by
    apply row_37
    exact row_91
  -- chapter_239_line_35: GL tag expansion.
  have row_35 : ((N zero) ∧ (N one)) := by
    simpa only [gl_and20] using (row_36)
  -- chapter_239_line_34: GL tag disintegration.
  have row_34 : (N one) := by
    exact row_35.2
  -- chapter_239_line_33: GL tag expansion for integration.
  have row_33 : ((gl_preorder N add x y) ↔ (¬ (∀ (c : α), ((N c) → (¬ (add x c y)))))) := by
    exact Iff.rfl
  -- chapter_239_line_32_rule: GL tag reformulation for integration >[bound].
  have row_32_rule : (∀ (cr32_1 : α), ((N cr32_1) → ((add x cr32_1 y) → (gl_preorder N add x y)))) := by
    intro cr32_1
    intro integration_premise_1
    intro integration_premise_2
    apply (row_33).2
    intro universal_counterexample
    exact universal_counterexample cr32_1 integration_premise_1 integration_premise_2
  -- chapter_239_line_32: GL tag reformulation for integration >[bound].
  have row_32 : (gl_implication39 N x y add) := by
    simpa only [gl_implication39] using row_32_rule
  -- chapter_239_line_31: GL tag expansion.
  have row_31 : (∀ (b : α), ((N b) → ((add x b y) → (gl_preorder N add x y)))) := by
    simpa only [gl_implication39] using (row_32)
  -- chapter_239_line_30: GL tag implication.
  have row_30 : (gl_preorder N add x y) := by
    apply row_31
    exact row_34
    exact row_38
  have rule_row_29 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_239_line_29: GL tag implication.
  have row_29 : (x = y) := by
    apply rule_row_29
    exact row_30
    exact row_46
  have rule_row_28 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_239_line_28: GL tag implication.
  have row_28 : (y = x) := by
    apply rule_row_28
    exact row_46
    exact row_30
  -- chapter_239_line_27: GL tag equality1.
  have row_27 : (succ y x) := by
    have equality_source := row_68
    have equality_step_1 := row_28
    have equality_step_2 := row_29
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
  -- chapter_239_line_26: GL tag equality1.
  have row_26 : (gl_preorder N add x y) := by
    have equality_source := row_30
    have equality_step_1 := row_45
    revert equality_source
    revert equality_step_1
    generalize y = equality_name_1
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  have rule_row_25 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_239_line_25: GL tag implication.
  have row_25 : (x = y) := by
    apply rule_row_25
    exact row_26
    exact row_43
  -- chapter_239_line_24: GL tag equality1.
  have row_24 : (N y) := by
    have equality_source := row_56
    have equality_step_1 := row_45
    revert equality_source
    revert equality_step_1
    generalize y = equality_name_1
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_239_line_23: GL tag implication.
  have row_23 : (add y zero y) := by
    apply row_73
    exact row_45
    exact row_56
    exact row_24
  -- chapter_239_line_22: GL tag symmetry of equality.
  have row_22 : (y = y) := by
    exact Eq.symm row_45
  -- chapter_239_line_21: GL tag equality1.
  have row_21 : (add y zero y) := by
    have equality_source := row_23
    have equality_step_1 := row_22
    revert equality_source
    revert equality_step_1
    generalize y = equality_name_1
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_239_line_20: GL tag equality1.
  have row_20 : (add y zero x) := by
    have equality_source := row_21
    have equality_step_1 := row_28
    revert equality_source
    revert equality_step_1
    generalize y = equality_name_1
    generalize x = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  have rule_row_19 := peano_source_020 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_239_line_19: GL tag implication.
  have row_19 : (zero = y) := by
    apply rule_row_19
    exact row_27
    exact row_20
  -- chapter_239_line_18: GL tag implication.
  have row_18 : (add y zero y) := by
    apply row_73
    exact row_22
    exact row_24
    exact row_56
  -- chapter_239_line_17: GL tag expansion.
  have row_17 : (¬ (∀ (t : α), ((N t) → (¬ (add x zero t))))) := by
    simpa only [gl_existence1] using (row_49)
  have exists_row_17 : ∃ (t : α), ((N t) ∧ (add x zero t)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_17
      intro t counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨t, counterexample_premise_0, counterexample_head⟩
  obtain ⟨t, witness_row_17⟩ := exists_row_17
  -- chapter_239_line_16: GL tag disintegration.
  have row_16 : (add x zero t) := by
    exact witness_row_17.2
  -- chapter_239_line_15: GL tag expansion.
  have row_15 : (¬ (∀ (z : α), ((N z) → (¬ (add x zero z))))) := by
    simpa only [gl_existence1] using (row_49)
  have exists_row_15 : ∃ (z : α), ((N z) ∧ (add x zero z)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_15
      intro z counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨z, counterexample_premise_0, counterexample_head⟩
  obtain ⟨z, witness_row_15⟩ := exists_row_15
  -- chapter_239_line_14: GL tag disintegration.
  have row_14 : (add x zero z) := by
    exact witness_row_15.2
  -- chapter_239_line_13: GL tag implication.
  have row_13 : (t = z) := by
    apply row_79
    exact row_62
    exact row_57
    exact row_16
    exact row_14
  -- chapter_239_line_12: GL tag implication.
  have row_12 : (x = t) := by
    apply row_75
    exact row_62
    exact row_16
  -- chapter_239_line_11: GL tag equality2.
  have row_11 : (x = z) := by
    exact Eq.trans row_12 row_13
  -- chapter_239_line_10: GL tag equality1.
  have row_10 : (gl_preorder N add z y) := by
    have equality_source := row_30
    have equality_step_1 := row_11
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize z = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_239_line_9: GL tag equality1.
  have row_9 : (gl_preorder N add y z) := by
    have equality_source := row_46
    have equality_step_1 := row_11
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize z = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  have rule_row_8 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_239_line_8: GL tag implication.
  have row_8 : (y = z) := by
    apply rule_row_8
    exact row_9
    exact row_10
  -- chapter_239_line_7: GL tag equality1.
  have row_7 : (add y one z) := by
    have equality_source := row_38
    have equality_step_1 := row_8
    have equality_step_2 := row_25
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize y = equality_name_1
    generalize z = equality_name_2
    generalize x = equality_name_3
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_239_line_6: GL tag implication.
  have row_6 : (succ y z) := by
    apply row_71
    exact row_57
    exact row_91
    exact row_18
    exact row_7
  have rule_row_5 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_239_line_5: GL tag implication.
  have row_5 : (z = y) := by
    apply rule_row_5
    exact row_10
    exact row_9
  -- chapter_239_line_4: GL tag symmetry of equality.
  have row_4 : (y = zero) := by
    exact Eq.symm row_19
  -- chapter_239_line_3: GL tag equality2.
  have row_3 : (z = zero) := by
    exact Eq.trans row_5 row_4
  -- chapter_239_line_2: GL tag equality1.
  have row_2 : (succ zero zero) := by
    have equality_source := row_6
    have equality_step_1 := row_4
    have equality_step_2 := row_3
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize y = equality_name_1
    generalize zero = equality_name_2
    generalize z = equality_name_3
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_239_line_1: GL tag contradiction.
  have row_1 : (¬ (gl_sequence N add zero y f)) := by
    exact False.elim (row_50 row_2)
  exact row_1 reductio

theorem gauss_source_128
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
  -- chapter_240_line_78: GL tag task formulation.
  have row_78 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_240_line_77: GL tag expansion.
  have row_77 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_78)
  -- chapter_240_line_76: GL tag disintegration.
  have row_76 : (succ zero one) := by
    exact row_77.1.1.2
  -- chapter_240_line_75: GL tag disintegration.
  have row_75 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_77.1.1.1
  -- chapter_240_line_74: GL tag expansion.
  have row_74 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_75)
  -- chapter_240_line_73: GL tag disintegration.
  have row_73 : (gl_implication21 N zero add) := by
    exact row_74.1.1.1.1.1.1.1.1.2
  -- chapter_240_line_72: GL tag expansion.
  have row_72 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_73)
  -- chapter_240_line_71: GL tag disintegration.
  have row_71 : (gl_fXY succ N N) := by
    exact row_74.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_240_line_70: GL tag expansion.
  have row_70 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_71)
  -- chapter_240_line_69: GL tag disintegration.
  have row_69 : (gl_implication1 succ N) := by
    exact row_70.1.1.2
  -- chapter_240_line_68: GL tag expansion.
  have row_68 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_69)
  -- chapter_240_line_67: GL tag disintegration.
  have row_67 : (gl_implication0 succ N) := by
    exact row_70.1.1.1
  -- chapter_240_line_66: GL tag expansion.
  have row_66 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_67)
  -- chapter_240_line_65: GL tag disintegration.
  have row_65 : (gl_fXYZ add N N N) := by
    exact row_74.1.1.1.1.1.1.1.1.1.2
  -- chapter_240_line_64: GL tag expansion.
  have row_64 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_65)
  -- chapter_240_line_63: GL tag disintegration.
  have row_63 : (gl_implication19 N N add) := by
    exact row_64.2
  -- chapter_240_line_62: GL tag expansion.
  have row_62 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (∀ («c̃» : α), ((add «ã» «b̃» «c̃») → (∀ («d̃» : α), ((add «ã» «b̃» «d̃») → («c̃» = «d̃»))))))))) := by
    simpa only [gl_implication19] using (row_63)
  -- chapter_240_line_61: GL tag disintegration.
  have row_61 : (gl_implication18 N N N add) := by
    exact row_64.1.2
  -- chapter_240_line_60: GL tag expansion.
  have row_60 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_61)
  -- chapter_240_line_59: GL tag disintegration.
  have row_59 : (gl_implication23 N succ add) := by
    exact row_74.1.1.1.1.1.1.2
  -- chapter_240_line_58: GL tag expansion.
  have row_58 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («d̃» : α), ((add «ã» «ỹ» «d̃») → (succ «c̃» «d̃»))))))))) := by
    simpa only [gl_implication23] using (row_59)
  -- chapter_240_line_57: GL tag disintegration.
  have row_57 : (gl_implication9 N zero succ) := by
    exact row_74.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_240_line_56: GL tag expansion.
  have row_56 : (∀ («x̃» : α), ((N «x̃») → (¬ (succ «x̃» zero)))) := by
    simpa only [gl_implication9] using (row_57)
  -- chapter_240_line_55: GL tag task formulation.
  have row_55 : (succ x y) := by
    exact premise_1
  -- chapter_240_line_54: GL tag task formulation.
  have row_54 : (gl_limitSet N add M x L) := by
    exact premise_2
  -- chapter_240_line_53: GL tag task formulation.
  have row_53 : (gl_interval N add zero x M) := by
    exact premise_3
  -- chapter_240_line_52: GL tag task formulation.
  have row_52 : (gl_interval N add zero y L) := by
    exact reductio
  -- chapter_240_line_51: GL tag expansion.
  have row_51 : (((gl_subset L M) ∧ (gl_implication42 L N add x)) ∧ (gl_implication79 M N add x L)) := by
    simpa only [gl_limitSet] using (row_54)
  -- chapter_240_line_50: GL tag disintegration.
  have row_50 : (gl_implication42 L N add x) := by
    exact row_51.1.2
  -- chapter_240_line_49: GL tag expansion.
  have row_49 : (∀ («ñ» : α), ((L «ñ») → (gl_preorder N add «ñ» x))) := by
    simpa only [gl_implication42] using (row_50)
  -- chapter_240_line_48: GL tag expansion.
  have row_48 : (((((gl_implication41 M N add zero) ∧ (gl_implication42 M N add x)) ∧ (gl_implication43 N add zero x M)) ∧ (N zero)) ∧ (N x)) := by
    simpa only [gl_interval] using (row_53)
  -- chapter_240_line_47: GL tag disintegration.
  have row_47 : (N x) := by
    exact row_48.2
  -- chapter_240_line_46: GL tag expansion.
  have row_46 : (((((gl_implication41 L N add zero) ∧ (gl_implication42 L N add y)) ∧ (gl_implication43 N add zero y L)) ∧ (N zero)) ∧ (N y)) := by
    simpa only [gl_interval] using (row_52)
  -- chapter_240_line_45: GL tag disintegration.
  have row_45 : (N zero) := by
    exact row_46.1.2
  -- chapter_240_line_44: GL tag implication.
  have row_44 : (¬ (succ zero zero)) := by
    apply row_56
    exact row_45
  -- chapter_240_line_43: GL tag implication.
  have row_43 : (gl_existence1 N x zero add) := by
    apply row_60
    exact row_47
    exact row_45
  -- chapter_240_line_42: GL tag theorem.
  have row_42 := gauss_source_121 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_240_line_41: GL tag implication.
  have row_41 : (L y) := by
    apply row_42
    exact row_52
  -- chapter_240_line_40: GL tag implication.
  have row_40 : (gl_preorder N add y x) := by
    apply row_49
    exact row_41
  -- chapter_240_line_39: GL tag expansion for integration.
  have row_39 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_240_line_38_rule: GL tag reformulation for integration and.
  have row_38_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_240_line_38: GL tag reformulation for integration and.
  have row_38 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_38_rule
  -- chapter_240_line_37: GL tag expansion.
  have row_37 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_38)
  -- chapter_240_line_36: GL tag implication.
  have row_36 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_37
    exact row_75
    exact row_76
  have rule_row_35 := peano_source_044 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_240_line_35: GL tag implication.
  have row_35 : (add x one y) := by
    apply rule_row_35
    exact row_55
  -- chapter_240_line_34: GL tag implication grouping.
  have row_34 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (gl_and20 «x̃» N «ỹ» N))) := by
    have auxiliary_source_1 := row_66
    have auxiliary_source_2 := row_68
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_premise
    exact ⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise)⟩
  -- chapter_240_line_33: GL tag implication.
  have row_33 : (gl_and20 zero N one N) := by
    apply row_34
    exact row_76
  -- chapter_240_line_32: GL tag expansion.
  have row_32 : ((N zero) ∧ (N one)) := by
    simpa only [gl_and20] using (row_33)
  -- chapter_240_line_31: GL tag disintegration.
  have row_31 : (N one) := by
    exact row_32.2
  -- chapter_240_line_30: GL tag expansion for integration.
  have row_30 : ((gl_preorder N add x y) ↔ (¬ (∀ (c : α), ((N c) → (¬ (add x c y)))))) := by
    exact Iff.rfl
  -- chapter_240_line_29_rule: GL tag reformulation for integration >[bound].
  have row_29_rule : (∀ (cr29_1 : α), ((N cr29_1) → ((add x cr29_1 y) → (gl_preorder N add x y)))) := by
    intro cr29_1
    intro integration_premise_1
    intro integration_premise_2
    apply (row_30).2
    intro universal_counterexample
    exact universal_counterexample cr29_1 integration_premise_1 integration_premise_2
  -- chapter_240_line_29: GL tag reformulation for integration >[bound].
  have row_29 : (gl_implication39 N x y add) := by
    simpa only [gl_implication39] using row_29_rule
  -- chapter_240_line_28: GL tag expansion.
  have row_28 : (∀ (b : α), ((N b) → ((add x b y) → (gl_preorder N add x y)))) := by
    simpa only [gl_implication39] using (row_29)
  -- chapter_240_line_27: GL tag implication.
  have row_27 : (gl_preorder N add x y) := by
    apply row_28
    exact row_31
    exact row_35
  -- chapter_240_line_26: GL tag expansion.
  have row_26 : (¬ (∀ (t : α), ((N t) → (¬ (add x zero t))))) := by
    simpa only [gl_existence1] using (row_43)
  have exists_row_26 : ∃ (t : α), ((N t) ∧ (add x zero t)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_26
      intro t counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨t, counterexample_premise_0, counterexample_head⟩
  obtain ⟨t, witness_row_26⟩ := exists_row_26
  -- chapter_240_line_25: GL tag disintegration.
  have row_25 : (add x zero t) := by
    exact witness_row_26.2
  -- chapter_240_line_24: GL tag expansion.
  have row_24 : (¬ (∀ (z : α), ((N z) → (¬ (add x zero z))))) := by
    simpa only [gl_existence1] using (row_43)
  have exists_row_24 : ∃ (z : α), ((N z) ∧ (add x zero z)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_24
      intro z counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨z, counterexample_premise_0, counterexample_head⟩
  obtain ⟨z, witness_row_24⟩ := exists_row_24
  -- chapter_240_line_23: GL tag disintegration.
  have row_23 : (add x zero z) := by
    exact witness_row_24.2
  -- chapter_240_line_22: GL tag implication.
  have row_22 : (z = t) := by
    apply row_62
    exact row_47
    exact row_45
    exact row_23
    exact row_25
  -- chapter_240_line_21: GL tag implication.
  have row_21 : (t = z) := by
    apply row_62
    exact row_47
    exact row_45
    exact row_25
    exact row_23
  -- chapter_240_line_20: GL tag implication.
  have row_20 : (x = t) := by
    apply row_72
    exact row_47
    exact row_25
  -- chapter_240_line_19: GL tag equality2.
  have row_19 : (x = z) := by
    exact Eq.trans row_20 row_21
  -- chapter_240_line_18: GL tag symmetry of equality.
  have row_18 : (t = x) := by
    exact Eq.symm row_20
  -- chapter_240_line_17: GL tag equality2.
  have row_17 : (z = x) := by
    exact Eq.trans row_22 row_18
  have rule_row_16 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_240_line_16: GL tag implication.
  have row_16 : (x = y) := by
    apply rule_row_16
    exact row_27
    exact row_40
  -- chapter_240_line_15: GL tag equality1.
  have row_15 : (add y zero x) := by
    have equality_source := row_23
    have equality_step_1 := row_16
    have equality_step_2 := row_17
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize x = equality_name_1
    generalize y = equality_name_2
    generalize z = equality_name_3
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  have rule_row_14 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_240_line_14: GL tag implication.
  have row_14 : (y = x) := by
    apply rule_row_14
    exact row_40
    exact row_27
  -- chapter_240_line_13: GL tag equality1.
  have row_13 : (succ y x) := by
    have equality_source := row_55
    have equality_step_1 := row_14
    have equality_step_2 := row_16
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
  have rule_row_12 := peano_source_020 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_240_line_12: GL tag implication.
  have row_12 : (zero = y) := by
    apply rule_row_12
    exact row_13
    exact row_15
  -- chapter_240_line_11: GL tag symmetry of equality.
  have row_11 : (y = zero) := by
    exact Eq.symm row_12
  -- chapter_240_line_10: GL tag equality1.
  have row_10 : (gl_preorder N add z y) := by
    have equality_source := row_27
    have equality_step_1 := row_19
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize z = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_240_line_9: GL tag equality1.
  have row_9 : (gl_preorder N add y z) := by
    have equality_source := row_40
    have equality_step_1 := row_19
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize z = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  have rule_row_8 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_240_line_8: GL tag implication.
  have row_8 : (z = y) := by
    apply rule_row_8
    exact row_10
    exact row_9
  -- chapter_240_line_7: GL tag equality2.
  have row_7 : (z = zero) := by
    exact Eq.trans row_8 row_11
  have rule_row_6 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_240_line_6: GL tag implication.
  have row_6 : (y = z) := by
    apply rule_row_6
    exact row_9
    exact row_10
  -- chapter_240_line_5: GL tag equality1.
  have row_5 : (add y one z) := by
    have equality_source := row_35
    have equality_step_1 := row_6
    have equality_step_2 := row_16
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize y = equality_name_1
    generalize z = equality_name_2
    generalize x = equality_name_3
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_240_line_4: GL tag implication.
  have row_4 : (succ x z) := by
    apply row_58
    exact row_45
    exact row_76
    exact row_15
    exact row_5
  -- chapter_240_line_3: GL tag equality2.
  have row_3 : (x = zero) := by
    exact Eq.trans row_16 row_11
  -- chapter_240_line_2: GL tag equality1.
  have row_2 : (succ zero zero) := by
    have equality_source := row_4
    have equality_step_1 := row_3
    have equality_step_2 := row_7
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize x = equality_name_1
    generalize zero = equality_name_2
    generalize z = equality_name_3
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_240_line_1: GL tag contradiction.
  have row_1 : (¬ (gl_interval N add zero y L)) := by
    exact False.elim (row_44 row_2)
  exact row_1 reductio

theorem gauss_source_134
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
  -- chapter_248_line_65: GL tag task formulation.
  have row_65 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_248_line_64: GL tag expansion.
  have row_64 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_65)
  -- chapter_248_line_63: GL tag disintegration.
  have row_63 : (succ zero one) := by
    exact row_64.1.1.2
  -- chapter_248_line_62: GL tag disintegration.
  have row_62 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_64.1.1.1
  -- chapter_248_line_61: GL tag expansion.
  have row_61 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_62)
  -- chapter_248_line_60: GL tag disintegration.
  have row_60 : (gl_implication21 N zero add) := by
    exact row_61.1.1.1.1.1.1.1.1.2
  -- chapter_248_line_59: GL tag expansion.
  have row_59 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_60)
  -- chapter_248_line_58: GL tag disintegration.
  have row_58 : (gl_fXY succ N N) := by
    exact row_61.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_248_line_57: GL tag expansion.
  have row_57 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_58)
  -- chapter_248_line_56: GL tag disintegration.
  have row_56 : (gl_implication0 succ N) := by
    exact row_57.1.1.1
  -- chapter_248_line_55: GL tag expansion.
  have row_55 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_56)
  -- chapter_248_line_54: GL tag disintegration.
  have row_54 : (gl_fXYZ add N N N) := by
    exact row_61.1.1.1.1.1.1.1.1.1.2
  -- chapter_248_line_53: GL tag expansion.
  have row_53 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_54)
  -- chapter_248_line_52: GL tag disintegration.
  have row_52 : (gl_implication18 N N N add) := by
    exact row_53.1.2
  -- chapter_248_line_51: GL tag expansion.
  have row_51 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_52)
  -- chapter_248_line_50: GL tag disintegration.
  have row_50 : (gl_implication23 N succ add) := by
    exact row_61.1.1.1.1.1.1.2
  -- chapter_248_line_49: GL tag expansion.
  have row_49 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («d̃» : α), ((add «ã» «ỹ» «d̃») → (succ «c̃» «d̃»))))))))) := by
    simpa only [gl_implication23] using (row_50)
  -- chapter_248_line_48: GL tag disintegration.
  have row_48 : (gl_implication9 N zero succ) := by
    exact row_61.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_248_line_47: GL tag expansion.
  have row_47 : (∀ («x̃» : α), ((N «x̃») → (¬ (succ «x̃» zero)))) := by
    simpa only [gl_implication9] using (row_48)
  -- chapter_248_line_46: GL tag task formulation.
  have row_46 : (succ x y) := by
    exact premise_1
  -- chapter_248_line_45: GL tag task formulation.
  have row_45 : (gl_limitSet N add M x L) := by
    exact premise_2
  -- chapter_248_line_44: GL tag task formulation.
  have row_44 : (gl_interval N add zero one M) := by
    exact premise_3
  -- chapter_248_line_43: GL tag task formulation.
  have row_43 : (gl_interval N add zero y L) := by
    exact reductio
  -- chapter_248_line_42: GL tag implication.
  have row_42 : (N x) := by
    apply row_55
    exact row_46
  -- chapter_248_line_41: GL tag expansion.
  have row_41 : (((((gl_implication41 L N add zero) ∧ (gl_implication42 L N add y)) ∧ (gl_implication43 N add zero y L)) ∧ (N zero)) ∧ (N y)) := by
    simpa only [gl_interval] using (row_43)
  -- chapter_248_line_40: GL tag disintegration.
  have row_40 : (N zero) := by
    exact row_41.1.2
  -- chapter_248_line_39: GL tag implication.
  have row_39 : (¬ (succ zero zero)) := by
    apply row_47
    exact row_40
  -- chapter_248_line_38: GL tag implication.
  have row_38 : (gl_existence1 N x zero add) := by
    apply row_51
    exact row_42
    exact row_40
  -- chapter_248_line_37: GL tag expansion.
  have row_37 : (¬ (∀ (z : α), ((N z) → (¬ (add x zero z))))) := by
    simpa only [gl_existence1] using (row_38)
  have exists_row_37 : ∃ (z : α), ((N z) ∧ (add x zero z)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_37
      intro z counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨z, counterexample_premise_0, counterexample_head⟩
  obtain ⟨z, witness_row_37⟩ := exists_row_37
  -- chapter_248_line_36: GL tag disintegration.
  have row_36 : (add x zero z) := by
    exact witness_row_37.2
  -- chapter_248_line_35: GL tag implication.
  have row_35 : (x = z) := by
    apply row_59
    exact row_42
    exact row_36
  -- chapter_248_line_34: GL tag expansion.
  have row_34 : (((gl_subset L M) ∧ (gl_implication42 L N add x)) ∧ (gl_implication79 M N add x L)) := by
    simpa only [gl_limitSet] using (row_45)
  -- chapter_248_line_33: GL tag disintegration.
  have row_33 : (gl_implication42 L N add x) := by
    exact row_34.1.2
  -- chapter_248_line_32: GL tag expansion.
  have row_32 : (∀ («ñ» : α), ((L «ñ») → (gl_preorder N add «ñ» x))) := by
    simpa only [gl_implication42] using (row_33)
  -- chapter_248_line_31: GL tag theorem.
  have row_31 := gauss_source_121 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_248_line_30: GL tag implication.
  have row_30 : (L y) := by
    apply row_31
    exact row_43
  -- chapter_248_line_29: GL tag implication.
  have row_29 : (gl_preorder N add y x) := by
    apply row_32
    exact row_30
  -- chapter_248_line_28: GL tag equality1.
  have row_28 : (gl_preorder N add y z) := by
    have equality_source := row_29
    have equality_step_1 := row_35
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize z = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_248_line_27: GL tag expansion for integration.
  have row_27 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_248_line_26_rule: GL tag reformulation for integration and.
  have row_26_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_248_line_26: GL tag reformulation for integration and.
  have row_26 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_26_rule
  -- chapter_248_line_25: GL tag expansion.
  have row_25 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_26)
  -- chapter_248_line_24: GL tag implication.
  have row_24 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_25
    exact row_62
    exact row_63
  have rule_row_23 := peano_source_044 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_248_line_23: GL tag implication.
  have row_23 : (add x one y) := by
    apply rule_row_23
    exact row_46
  -- chapter_248_line_22: GL tag expansion.
  have row_22 : (((((gl_implication41 M N add zero) ∧ (gl_implication42 M N add one)) ∧ (gl_implication43 N add zero one M)) ∧ (N zero)) ∧ (N one)) := by
    simpa only [gl_interval] using (row_44)
  -- chapter_248_line_21: GL tag disintegration.
  have row_21 : (N one) := by
    exact row_22.2
  -- chapter_248_line_20: GL tag expansion for integration.
  have row_20 : ((gl_preorder N add x y) ↔ (¬ (∀ (c : α), ((N c) → (¬ (add x c y)))))) := by
    exact Iff.rfl
  -- chapter_248_line_19_rule: GL tag reformulation for integration >[bound].
  have row_19_rule : (∀ (cr19_1 : α), ((N cr19_1) → ((add x cr19_1 y) → (gl_preorder N add x y)))) := by
    intro cr19_1
    intro integration_premise_1
    intro integration_premise_2
    apply (row_20).2
    intro universal_counterexample
    exact universal_counterexample cr19_1 integration_premise_1 integration_premise_2
  -- chapter_248_line_19: GL tag reformulation for integration >[bound].
  have row_19 : (gl_implication39 N x y add) := by
    simpa only [gl_implication39] using row_19_rule
  -- chapter_248_line_18: GL tag expansion.
  have row_18 : (∀ (b : α), ((N b) → ((add x b y) → (gl_preorder N add x y)))) := by
    simpa only [gl_implication39] using (row_19)
  -- chapter_248_line_17: GL tag implication.
  have row_17 : (gl_preorder N add x y) := by
    apply row_18
    exact row_21
    exact row_23
  have rule_row_16 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_248_line_16: GL tag implication.
  have row_16 : (y = x) := by
    apply rule_row_16
    exact row_29
    exact row_17
  have rule_row_15 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_248_line_15: GL tag implication.
  have row_15 : (x = y) := by
    apply rule_row_15
    exact row_17
    exact row_29
  -- chapter_248_line_14: GL tag equality1.
  have row_14 : (succ y x) := by
    have equality_source := row_46
    have equality_step_1 := row_16
    have equality_step_2 := row_15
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
  -- chapter_248_line_13: GL tag equality1.
  have row_13 : (gl_preorder N add z y) := by
    have equality_source := row_17
    have equality_step_1 := row_35
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize z = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  have rule_row_12 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_248_line_12: GL tag implication.
  have row_12 : (y = z) := by
    apply rule_row_12
    exact row_28
    exact row_13
  -- chapter_248_line_11: GL tag equality1.
  have row_11 : (add y one z) := by
    have equality_source := row_23
    have equality_step_1 := row_12
    have equality_step_2 := row_15
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize y = equality_name_1
    generalize z = equality_name_2
    generalize x = equality_name_3
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_248_line_10: GL tag symmetry of equality.
  have row_10 : (z = x) := by
    exact Eq.symm row_35
  -- chapter_248_line_9: GL tag equality1.
  have row_9 : (add y zero x) := by
    have equality_source := row_36
    have equality_step_1 := row_15
    have equality_step_2 := row_10
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize x = equality_name_1
    generalize y = equality_name_2
    generalize z = equality_name_3
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_248_line_8: GL tag implication.
  have row_8 : (succ x z) := by
    apply row_49
    exact row_40
    exact row_63
    exact row_9
    exact row_11
  have rule_row_7 := peano_source_020 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_248_line_7: GL tag implication.
  have row_7 : (zero = y) := by
    apply rule_row_7
    exact row_14
    exact row_9
  -- chapter_248_line_6: GL tag symmetry of equality.
  have row_6 : (y = zero) := by
    exact Eq.symm row_7
  have rule_row_5 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_248_line_5: GL tag implication.
  have row_5 : (z = y) := by
    apply rule_row_5
    exact row_13
    exact row_28
  -- chapter_248_line_4: GL tag equality2.
  have row_4 : (z = zero) := by
    exact Eq.trans row_5 row_6
  -- chapter_248_line_3: GL tag equality2.
  have row_3 : (x = zero) := by
    exact Eq.trans row_15 row_6
  -- chapter_248_line_2: GL tag equality1.
  have row_2 : (succ zero zero) := by
    have equality_source := row_8
    have equality_step_1 := row_3
    have equality_step_2 := row_4
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize x = equality_name_1
    generalize zero = equality_name_2
    generalize z = equality_name_3
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_248_line_1: GL tag contradiction.
  have row_1 : (¬ (gl_interval N add zero y L)) := by
    exact False.elim (row_39 row_2)
  exact row_1 reductio

theorem gauss_source_136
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
  -- chapter_250_line_81: GL tag task formulation.
  have row_81 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_250_line_80: GL tag expansion.
  have row_80 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_81)
  -- chapter_250_line_79: GL tag disintegration.
  have row_79 : (succ zero one) := by
    exact row_80.1.1.2
  -- chapter_250_line_78: GL tag disintegration.
  have row_78 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_80.1.1.1
  -- chapter_250_line_77: GL tag expansion.
  have row_77 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_78)
  -- chapter_250_line_76: GL tag disintegration.
  have row_76 : (gl_implication21 N zero add) := by
    exact row_77.1.1.1.1.1.1.1.1.2
  -- chapter_250_line_75: GL tag expansion.
  have row_75 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_76)
  -- chapter_250_line_74: GL tag disintegration.
  have row_74 : (gl_fXY succ N N) := by
    exact row_77.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_250_line_73: GL tag expansion.
  have row_73 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_74)
  -- chapter_250_line_72: GL tag disintegration.
  have row_72 : (gl_implication1 succ N) := by
    exact row_73.1.1.2
  -- chapter_250_line_71: GL tag expansion.
  have row_71 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_72)
  -- chapter_250_line_70: GL tag disintegration.
  have row_70 : (gl_implication0 succ N) := by
    exact row_73.1.1.1
  -- chapter_250_line_69: GL tag expansion.
  have row_69 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_70)
  -- chapter_250_line_68: GL tag disintegration.
  have row_68 : (gl_fXYZ add N N N) := by
    exact row_77.1.1.1.1.1.1.1.1.1.2
  -- chapter_250_line_67: GL tag expansion.
  have row_67 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_68)
  -- chapter_250_line_66: GL tag disintegration.
  have row_66 : (gl_implication19 N N add) := by
    exact row_67.2
  -- chapter_250_line_65: GL tag expansion.
  have row_65 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (∀ («c̃» : α), ((add «ã» «b̃» «c̃») → (∀ («d̃» : α), ((add «ã» «b̃» «d̃») → («c̃» = «d̃»))))))))) := by
    simpa only [gl_implication19] using (row_66)
  -- chapter_250_line_64: GL tag disintegration.
  have row_64 : (gl_implication18 N N N add) := by
    exact row_67.1.2
  -- chapter_250_line_63: GL tag expansion.
  have row_63 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_64)
  -- chapter_250_line_62: GL tag disintegration.
  have row_62 : (gl_implication23 N succ add) := by
    exact row_77.1.1.1.1.1.1.2
  -- chapter_250_line_61: GL tag expansion.
  have row_61 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («d̃» : α), ((add «ã» «ỹ» «d̃») → (succ «c̃» «d̃»))))))))) := by
    simpa only [gl_implication23] using (row_62)
  -- chapter_250_line_60: GL tag disintegration.
  have row_60 : (gl_implication9 N zero succ) := by
    exact row_77.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_250_line_59: GL tag expansion.
  have row_59 : (∀ («x̃» : α), ((N «x̃») → (¬ (succ «x̃» zero)))) := by
    simpa only [gl_implication9] using (row_60)
  -- chapter_250_line_58: GL tag task formulation.
  have row_58 : (succ x y) := by
    exact premise_1
  -- chapter_250_line_57: GL tag task formulation.
  have row_57 : (gl_limitSet N add M one L) := by
    exact premise_2
  -- chapter_250_line_56: GL tag task formulation.
  have row_56 : (gl_interval N add zero x M) := by
    exact premise_3
  -- chapter_250_line_55: GL tag task formulation.
  have row_55 : (gl_interval N add zero y L) := by
    exact reductio
  -- chapter_250_line_54: GL tag expansion.
  have row_54 : (((((gl_implication41 M N add zero) ∧ (gl_implication42 M N add x)) ∧ (gl_implication43 N add zero x M)) ∧ (N zero)) ∧ (N x)) := by
    simpa only [gl_interval] using (row_56)
  -- chapter_250_line_53: GL tag disintegration.
  have row_53 : (gl_implication42 M N add x) := by
    exact row_54.1.1.1.2
  -- chapter_250_line_52: GL tag expansion.
  have row_52 : (∀ («ñ» : α), ((M «ñ») → (gl_preorder N add «ñ» x))) := by
    simpa only [gl_implication42] using (row_53)
  -- chapter_250_line_51: GL tag disintegration.
  have row_51 : (N x) := by
    exact row_54.2
  -- chapter_250_line_50: GL tag expansion.
  have row_50 : (((gl_subset L M) ∧ (gl_implication42 L N add one)) ∧ (gl_implication79 M N add one L)) := by
    simpa only [gl_limitSet] using (row_57)
  -- chapter_250_line_49: GL tag disintegration.
  have row_49 : (gl_subset L M) := by
    exact row_50.1.1
  -- chapter_250_line_48: GL tag expansion.
  have row_48 : (∀ («x̃» : α), ((L «x̃») → (M «x̃»))) := by
    simpa only [gl_subset] using (row_49)
  -- chapter_250_line_47: GL tag expansion.
  have row_47 : (((((gl_implication41 L N add zero) ∧ (gl_implication42 L N add y)) ∧ (gl_implication43 N add zero y L)) ∧ (N zero)) ∧ (N y)) := by
    simpa only [gl_interval] using (row_55)
  -- chapter_250_line_46: GL tag disintegration.
  have row_46 : (N zero) := by
    exact row_47.1.2
  -- chapter_250_line_45: GL tag implication.
  have row_45 : (¬ (succ zero zero)) := by
    apply row_59
    exact row_46
  -- chapter_250_line_44: GL tag implication.
  have row_44 : (gl_existence1 N x zero add) := by
    apply row_63
    exact row_51
    exact row_46
  -- chapter_250_line_43: GL tag theorem.
  have row_43 := gauss_source_121 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_250_line_42: GL tag implication.
  have row_42 : (L y) := by
    apply row_43
    exact row_55
  -- chapter_250_line_41: GL tag implication.
  have row_41 : (M y) := by
    apply row_48
    exact row_42
  -- chapter_250_line_40: GL tag implication.
  have row_40 : (gl_preorder N add y x) := by
    apply row_52
    exact row_41
  -- chapter_250_line_39: GL tag expansion for integration.
  have row_39 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_250_line_38_rule: GL tag reformulation for integration and.
  have row_38_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_250_line_38: GL tag reformulation for integration and.
  have row_38 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_38_rule
  -- chapter_250_line_37: GL tag expansion.
  have row_37 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_38)
  -- chapter_250_line_36: GL tag implication.
  have row_36 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_37
    exact row_78
    exact row_79
  have rule_row_35 := peano_source_044 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_250_line_35: GL tag implication.
  have row_35 : (add x one y) := by
    apply rule_row_35
    exact row_58
  -- chapter_250_line_34: GL tag implication grouping.
  have row_34 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (gl_and20 «x̃» N «ỹ» N))) := by
    have auxiliary_source_1 := row_69
    have auxiliary_source_2 := row_71
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_premise
    exact ⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise)⟩
  -- chapter_250_line_33: GL tag implication.
  have row_33 : (gl_and20 zero N one N) := by
    apply row_34
    exact row_79
  -- chapter_250_line_32: GL tag expansion.
  have row_32 : ((N zero) ∧ (N one)) := by
    simpa only [gl_and20] using (row_33)
  -- chapter_250_line_31: GL tag disintegration.
  have row_31 : (N one) := by
    exact row_32.2
  -- chapter_250_line_30: GL tag expansion for integration.
  have row_30 : ((gl_preorder N add x y) ↔ (¬ (∀ (c : α), ((N c) → (¬ (add x c y)))))) := by
    exact Iff.rfl
  -- chapter_250_line_29_rule: GL tag reformulation for integration >[bound].
  have row_29_rule : (∀ (cr29_1 : α), ((N cr29_1) → ((add x cr29_1 y) → (gl_preorder N add x y)))) := by
    intro cr29_1
    intro integration_premise_1
    intro integration_premise_2
    apply (row_30).2
    intro universal_counterexample
    exact universal_counterexample cr29_1 integration_premise_1 integration_premise_2
  -- chapter_250_line_29: GL tag reformulation for integration >[bound].
  have row_29 : (gl_implication39 N x y add) := by
    simpa only [gl_implication39] using row_29_rule
  -- chapter_250_line_28: GL tag expansion.
  have row_28 : (∀ (b : α), ((N b) → ((add x b y) → (gl_preorder N add x y)))) := by
    simpa only [gl_implication39] using (row_29)
  -- chapter_250_line_27: GL tag implication.
  have row_27 : (gl_preorder N add x y) := by
    apply row_28
    exact row_31
    exact row_35
  -- chapter_250_line_26: GL tag expansion.
  have row_26 : (¬ (∀ (t : α), ((N t) → (¬ (add x zero t))))) := by
    simpa only [gl_existence1] using (row_44)
  have exists_row_26 : ∃ (t : α), ((N t) ∧ (add x zero t)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_26
      intro t counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨t, counterexample_premise_0, counterexample_head⟩
  obtain ⟨t, witness_row_26⟩ := exists_row_26
  -- chapter_250_line_25: GL tag disintegration.
  have row_25 : (add x zero t) := by
    exact witness_row_26.2
  -- chapter_250_line_24: GL tag expansion.
  have row_24 : (¬ (∀ (z : α), ((N z) → (¬ (add x zero z))))) := by
    simpa only [gl_existence1] using (row_44)
  have exists_row_24 : ∃ (z : α), ((N z) ∧ (add x zero z)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_24
      intro z counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨z, counterexample_premise_0, counterexample_head⟩
  obtain ⟨z, witness_row_24⟩ := exists_row_24
  -- chapter_250_line_23: GL tag disintegration.
  have row_23 : (add x zero z) := by
    exact witness_row_24.2
  -- chapter_250_line_22: GL tag implication.
  have row_22 : (z = t) := by
    apply row_65
    exact row_51
    exact row_46
    exact row_23
    exact row_25
  -- chapter_250_line_21: GL tag implication.
  have row_21 : (t = z) := by
    apply row_65
    exact row_51
    exact row_46
    exact row_25
    exact row_23
  -- chapter_250_line_20: GL tag implication.
  have row_20 : (x = t) := by
    apply row_75
    exact row_51
    exact row_25
  -- chapter_250_line_19: GL tag equality2.
  have row_19 : (x = z) := by
    exact Eq.trans row_20 row_21
  -- chapter_250_line_18: GL tag symmetry of equality.
  have row_18 : (t = x) := by
    exact Eq.symm row_20
  -- chapter_250_line_17: GL tag equality2.
  have row_17 : (z = x) := by
    exact Eq.trans row_22 row_18
  have rule_row_16 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_250_line_16: GL tag implication.
  have row_16 : (x = y) := by
    apply rule_row_16
    exact row_27
    exact row_40
  -- chapter_250_line_15: GL tag equality1.
  have row_15 : (add y zero x) := by
    have equality_source := row_23
    have equality_step_1 := row_16
    have equality_step_2 := row_17
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize x = equality_name_1
    generalize y = equality_name_2
    generalize z = equality_name_3
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  have rule_row_14 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_250_line_14: GL tag implication.
  have row_14 : (y = x) := by
    apply rule_row_14
    exact row_40
    exact row_27
  -- chapter_250_line_13: GL tag equality1.
  have row_13 : (succ y x) := by
    have equality_source := row_58
    have equality_step_1 := row_14
    have equality_step_2 := row_16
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
  have rule_row_12 := peano_source_020 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_250_line_12: GL tag implication.
  have row_12 : (zero = y) := by
    apply rule_row_12
    exact row_13
    exact row_15
  -- chapter_250_line_11: GL tag symmetry of equality.
  have row_11 : (y = zero) := by
    exact Eq.symm row_12
  -- chapter_250_line_10: GL tag equality1.
  have row_10 : (gl_preorder N add z y) := by
    have equality_source := row_27
    have equality_step_1 := row_19
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize z = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_250_line_9: GL tag equality1.
  have row_9 : (gl_preorder N add y z) := by
    have equality_source := row_40
    have equality_step_1 := row_19
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize z = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  have rule_row_8 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_250_line_8: GL tag implication.
  have row_8 : (z = y) := by
    apply rule_row_8
    exact row_10
    exact row_9
  -- chapter_250_line_7: GL tag equality2.
  have row_7 : (z = zero) := by
    exact Eq.trans row_8 row_11
  have rule_row_6 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_250_line_6: GL tag implication.
  have row_6 : (y = z) := by
    apply rule_row_6
    exact row_9
    exact row_10
  -- chapter_250_line_5: GL tag equality1.
  have row_5 : (add y one z) := by
    have equality_source := row_35
    have equality_step_1 := row_6
    have equality_step_2 := row_16
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize y = equality_name_1
    generalize z = equality_name_2
    generalize x = equality_name_3
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_250_line_4: GL tag implication.
  have row_4 : (succ x z) := by
    apply row_61
    exact row_46
    exact row_79
    exact row_15
    exact row_5
  -- chapter_250_line_3: GL tag equality2.
  have row_3 : (x = zero) := by
    exact Eq.trans row_16 row_11
  -- chapter_250_line_2: GL tag equality1.
  have row_2 : (succ zero zero) := by
    have equality_source := row_4
    have equality_step_1 := row_3
    have equality_step_2 := row_7
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize x = equality_name_1
    generalize zero = equality_name_2
    generalize z = equality_name_3
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_250_line_1: GL tag contradiction.
  have row_1 : (¬ (gl_interval N add zero y L)) := by
    exact False.elim (row_45 row_2)
  exact row_1 reductio

theorem gauss_source_138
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
  -- chapter_252_line_81: GL tag task formulation.
  have row_81 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_252_line_80: GL tag expansion.
  have row_80 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_81)
  -- chapter_252_line_79: GL tag disintegration.
  have row_79 : (succ zero one) := by
    exact row_80.1.1.2
  -- chapter_252_line_78: GL tag disintegration.
  have row_78 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_80.1.1.1
  -- chapter_252_line_77: GL tag expansion.
  have row_77 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_78)
  -- chapter_252_line_76: GL tag disintegration.
  have row_76 : (gl_implication21 N zero add) := by
    exact row_77.1.1.1.1.1.1.1.1.2
  -- chapter_252_line_75: GL tag expansion.
  have row_75 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_76)
  -- chapter_252_line_74: GL tag disintegration.
  have row_74 : (gl_fXY succ N N) := by
    exact row_77.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_252_line_73: GL tag expansion.
  have row_73 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_74)
  -- chapter_252_line_72: GL tag disintegration.
  have row_72 : (gl_implication1 succ N) := by
    exact row_73.1.1.2
  -- chapter_252_line_71: GL tag expansion.
  have row_71 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_72)
  -- chapter_252_line_70: GL tag disintegration.
  have row_70 : (gl_implication0 succ N) := by
    exact row_73.1.1.1
  -- chapter_252_line_69: GL tag expansion.
  have row_69 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_70)
  -- chapter_252_line_68: GL tag disintegration.
  have row_68 : (gl_fXYZ add N N N) := by
    exact row_77.1.1.1.1.1.1.1.1.1.2
  -- chapter_252_line_67: GL tag expansion.
  have row_67 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_68)
  -- chapter_252_line_66: GL tag disintegration.
  have row_66 : (gl_implication19 N N add) := by
    exact row_67.2
  -- chapter_252_line_65: GL tag expansion.
  have row_65 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (∀ («c̃» : α), ((add «ã» «b̃» «c̃») → (∀ («d̃» : α), ((add «ã» «b̃» «d̃») → («c̃» = «d̃»))))))))) := by
    simpa only [gl_implication19] using (row_66)
  -- chapter_252_line_64: GL tag disintegration.
  have row_64 : (gl_implication18 N N N add) := by
    exact row_67.1.2
  -- chapter_252_line_63: GL tag expansion.
  have row_63 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_64)
  -- chapter_252_line_62: GL tag disintegration.
  have row_62 : (gl_implication23 N succ add) := by
    exact row_77.1.1.1.1.1.1.2
  -- chapter_252_line_61: GL tag expansion.
  have row_61 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («d̃» : α), ((add «ã» «ỹ» «d̃») → (succ «c̃» «d̃»))))))))) := by
    simpa only [gl_implication23] using (row_62)
  -- chapter_252_line_60: GL tag disintegration.
  have row_60 : (gl_implication9 N zero succ) := by
    exact row_77.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_252_line_59: GL tag expansion.
  have row_59 : (∀ («x̃» : α), ((N «x̃») → (¬ (succ «x̃» zero)))) := by
    simpa only [gl_implication9] using (row_60)
  -- chapter_252_line_58: GL tag task formulation.
  have row_58 : (succ x y) := by
    exact premise_1
  -- chapter_252_line_57: GL tag task formulation.
  have row_57 : (gl_limitSet N add M two L) := by
    exact premise_2
  -- chapter_252_line_56: GL tag task formulation.
  have row_56 : (gl_interval N add zero x M) := by
    exact premise_3
  -- chapter_252_line_55: GL tag task formulation.
  have row_55 : (gl_interval N add zero y L) := by
    exact reductio
  -- chapter_252_line_54: GL tag expansion.
  have row_54 : (((((gl_implication41 M N add zero) ∧ (gl_implication42 M N add x)) ∧ (gl_implication43 N add zero x M)) ∧ (N zero)) ∧ (N x)) := by
    simpa only [gl_interval] using (row_56)
  -- chapter_252_line_53: GL tag disintegration.
  have row_53 : (gl_implication42 M N add x) := by
    exact row_54.1.1.1.2
  -- chapter_252_line_52: GL tag expansion.
  have row_52 : (∀ («ñ» : α), ((M «ñ») → (gl_preorder N add «ñ» x))) := by
    simpa only [gl_implication42] using (row_53)
  -- chapter_252_line_51: GL tag disintegration.
  have row_51 : (N x) := by
    exact row_54.2
  -- chapter_252_line_50: GL tag expansion.
  have row_50 : (((gl_subset L M) ∧ (gl_implication42 L N add two)) ∧ (gl_implication79 M N add two L)) := by
    simpa only [gl_limitSet] using (row_57)
  -- chapter_252_line_49: GL tag disintegration.
  have row_49 : (gl_subset L M) := by
    exact row_50.1.1
  -- chapter_252_line_48: GL tag expansion.
  have row_48 : (∀ («x̃» : α), ((L «x̃») → (M «x̃»))) := by
    simpa only [gl_subset] using (row_49)
  -- chapter_252_line_47: GL tag expansion.
  have row_47 : (((((gl_implication41 L N add zero) ∧ (gl_implication42 L N add y)) ∧ (gl_implication43 N add zero y L)) ∧ (N zero)) ∧ (N y)) := by
    simpa only [gl_interval] using (row_55)
  -- chapter_252_line_46: GL tag disintegration.
  have row_46 : (N zero) := by
    exact row_47.1.2
  -- chapter_252_line_45: GL tag implication.
  have row_45 : (¬ (succ zero zero)) := by
    apply row_59
    exact row_46
  -- chapter_252_line_44: GL tag implication.
  have row_44 : (gl_existence1 N x zero add) := by
    apply row_63
    exact row_51
    exact row_46
  -- chapter_252_line_43: GL tag theorem.
  have row_43 := gauss_source_121 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_252_line_42: GL tag implication.
  have row_42 : (L y) := by
    apply row_43
    exact row_55
  -- chapter_252_line_41: GL tag implication.
  have row_41 : (M y) := by
    apply row_48
    exact row_42
  -- chapter_252_line_40: GL tag implication.
  have row_40 : (gl_preorder N add y x) := by
    apply row_52
    exact row_41
  -- chapter_252_line_39: GL tag expansion for integration.
  have row_39 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_252_line_38_rule: GL tag reformulation for integration and.
  have row_38_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_252_line_38: GL tag reformulation for integration and.
  have row_38 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_38_rule
  -- chapter_252_line_37: GL tag expansion.
  have row_37 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_38)
  -- chapter_252_line_36: GL tag implication.
  have row_36 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_37
    exact row_78
    exact row_79
  have rule_row_35 := peano_source_044 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_252_line_35: GL tag implication.
  have row_35 : (add x one y) := by
    apply rule_row_35
    exact row_58
  -- chapter_252_line_34: GL tag implication grouping.
  have row_34 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (gl_and20 «x̃» N «ỹ» N))) := by
    have auxiliary_source_1 := row_69
    have auxiliary_source_2 := row_71
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_premise
    exact ⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise)⟩
  -- chapter_252_line_33: GL tag implication.
  have row_33 : (gl_and20 zero N one N) := by
    apply row_34
    exact row_79
  -- chapter_252_line_32: GL tag expansion.
  have row_32 : ((N zero) ∧ (N one)) := by
    simpa only [gl_and20] using (row_33)
  -- chapter_252_line_31: GL tag disintegration.
  have row_31 : (N one) := by
    exact row_32.2
  -- chapter_252_line_30: GL tag expansion for integration.
  have row_30 : ((gl_preorder N add x y) ↔ (¬ (∀ (c : α), ((N c) → (¬ (add x c y)))))) := by
    exact Iff.rfl
  -- chapter_252_line_29_rule: GL tag reformulation for integration >[bound].
  have row_29_rule : (∀ (cr29_1 : α), ((N cr29_1) → ((add x cr29_1 y) → (gl_preorder N add x y)))) := by
    intro cr29_1
    intro integration_premise_1
    intro integration_premise_2
    apply (row_30).2
    intro universal_counterexample
    exact universal_counterexample cr29_1 integration_premise_1 integration_premise_2
  -- chapter_252_line_29: GL tag reformulation for integration >[bound].
  have row_29 : (gl_implication39 N x y add) := by
    simpa only [gl_implication39] using row_29_rule
  -- chapter_252_line_28: GL tag expansion.
  have row_28 : (∀ (b : α), ((N b) → ((add x b y) → (gl_preorder N add x y)))) := by
    simpa only [gl_implication39] using (row_29)
  -- chapter_252_line_27: GL tag implication.
  have row_27 : (gl_preorder N add x y) := by
    apply row_28
    exact row_31
    exact row_35
  -- chapter_252_line_26: GL tag expansion.
  have row_26 : (¬ (∀ (t : α), ((N t) → (¬ (add x zero t))))) := by
    simpa only [gl_existence1] using (row_44)
  have exists_row_26 : ∃ (t : α), ((N t) ∧ (add x zero t)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_26
      intro t counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨t, counterexample_premise_0, counterexample_head⟩
  obtain ⟨t, witness_row_26⟩ := exists_row_26
  -- chapter_252_line_25: GL tag disintegration.
  have row_25 : (add x zero t) := by
    exact witness_row_26.2
  -- chapter_252_line_24: GL tag expansion.
  have row_24 : (¬ (∀ (z : α), ((N z) → (¬ (add x zero z))))) := by
    simpa only [gl_existence1] using (row_44)
  have exists_row_24 : ∃ (z : α), ((N z) ∧ (add x zero z)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_24
      intro z counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨z, counterexample_premise_0, counterexample_head⟩
  obtain ⟨z, witness_row_24⟩ := exists_row_24
  -- chapter_252_line_23: GL tag disintegration.
  have row_23 : (add x zero z) := by
    exact witness_row_24.2
  -- chapter_252_line_22: GL tag implication.
  have row_22 : (z = t) := by
    apply row_65
    exact row_51
    exact row_46
    exact row_23
    exact row_25
  -- chapter_252_line_21: GL tag implication.
  have row_21 : (t = z) := by
    apply row_65
    exact row_51
    exact row_46
    exact row_25
    exact row_23
  -- chapter_252_line_20: GL tag implication.
  have row_20 : (x = t) := by
    apply row_75
    exact row_51
    exact row_25
  -- chapter_252_line_19: GL tag equality2.
  have row_19 : (x = z) := by
    exact Eq.trans row_20 row_21
  -- chapter_252_line_18: GL tag symmetry of equality.
  have row_18 : (t = x) := by
    exact Eq.symm row_20
  -- chapter_252_line_17: GL tag equality2.
  have row_17 : (z = x) := by
    exact Eq.trans row_22 row_18
  have rule_row_16 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_252_line_16: GL tag implication.
  have row_16 : (x = y) := by
    apply rule_row_16
    exact row_27
    exact row_40
  -- chapter_252_line_15: GL tag equality1.
  have row_15 : (add y zero x) := by
    have equality_source := row_23
    have equality_step_1 := row_16
    have equality_step_2 := row_17
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize x = equality_name_1
    generalize y = equality_name_2
    generalize z = equality_name_3
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  have rule_row_14 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_252_line_14: GL tag implication.
  have row_14 : (y = x) := by
    apply rule_row_14
    exact row_40
    exact row_27
  -- chapter_252_line_13: GL tag equality1.
  have row_13 : (succ y x) := by
    have equality_source := row_58
    have equality_step_1 := row_14
    have equality_step_2 := row_16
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
  have rule_row_12 := peano_source_020 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_252_line_12: GL tag implication.
  have row_12 : (zero = y) := by
    apply rule_row_12
    exact row_13
    exact row_15
  -- chapter_252_line_11: GL tag symmetry of equality.
  have row_11 : (y = zero) := by
    exact Eq.symm row_12
  -- chapter_252_line_10: GL tag equality1.
  have row_10 : (gl_preorder N add z y) := by
    have equality_source := row_27
    have equality_step_1 := row_19
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize z = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_252_line_9: GL tag equality1.
  have row_9 : (gl_preorder N add y z) := by
    have equality_source := row_40
    have equality_step_1 := row_19
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize z = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  have rule_row_8 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_252_line_8: GL tag implication.
  have row_8 : (z = y) := by
    apply rule_row_8
    exact row_10
    exact row_9
  -- chapter_252_line_7: GL tag equality2.
  have row_7 : (z = zero) := by
    exact Eq.trans row_8 row_11
  have rule_row_6 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_252_line_6: GL tag implication.
  have row_6 : (y = z) := by
    apply rule_row_6
    exact row_9
    exact row_10
  -- chapter_252_line_5: GL tag equality1.
  have row_5 : (add y one z) := by
    have equality_source := row_35
    have equality_step_1 := row_6
    have equality_step_2 := row_16
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize y = equality_name_1
    generalize z = equality_name_2
    generalize x = equality_name_3
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_252_line_4: GL tag implication.
  have row_4 : (succ x z) := by
    apply row_61
    exact row_46
    exact row_79
    exact row_15
    exact row_5
  -- chapter_252_line_3: GL tag equality2.
  have row_3 : (x = zero) := by
    exact Eq.trans row_16 row_11
  -- chapter_252_line_2: GL tag equality1.
  have row_2 : (succ zero zero) := by
    have equality_source := row_4
    have equality_step_1 := row_3
    have equality_step_2 := row_7
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize x = equality_name_1
    generalize zero = equality_name_2
    generalize z = equality_name_3
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_252_line_1: GL tag contradiction.
  have row_1 : (¬ (gl_interval N add zero y L)) := by
    exact False.elim (row_45 row_2)
  exact row_1 reductio

theorem gauss_source_142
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
    : (∀ (x : α) (y : α), ((succ x y) → (∀ (f : GLBinaryRelation α), ((gl_sequence N add zero y f) → (¬ (gl_sequence N add zero x f)))))) := by
  intro x
  intro y
  intro premise_1
  intro f
  intro premise_2
  intro reductio
  -- chapter_256_line_87: GL tag task formulation.
  have row_87 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_256_line_86: GL tag expansion.
  have row_86 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_87)
  -- chapter_256_line_85: GL tag disintegration.
  have row_85 : (succ zero one) := by
    exact row_86.1.1.2
  -- chapter_256_line_84: GL tag disintegration.
  have row_84 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_86.1.1.1
  -- chapter_256_line_83: GL tag expansion.
  have row_83 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_84)
  -- chapter_256_line_82: GL tag disintegration.
  have row_82 : (gl_fXY succ N N) := by
    exact row_83.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_256_line_81: GL tag expansion.
  have row_81 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_82)
  -- chapter_256_line_80: GL tag disintegration.
  have row_80 : (gl_implication1 succ N) := by
    exact row_81.1.1.2
  -- chapter_256_line_79: GL tag expansion.
  have row_79 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_80)
  -- chapter_256_line_78: GL tag disintegration.
  have row_78 : (gl_implication0 succ N) := by
    exact row_81.1.1.1
  -- chapter_256_line_77: GL tag expansion.
  have row_77 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_78)
  -- chapter_256_line_76: GL tag disintegration.
  have row_76 : (gl_fXYZ add N N N) := by
    exact row_83.1.1.1.1.1.1.1.1.1.2
  -- chapter_256_line_75: GL tag expansion.
  have row_75 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_76)
  -- chapter_256_line_74: GL tag disintegration.
  have row_74 : (gl_implication18 N N N add) := by
    exact row_75.1.2
  -- chapter_256_line_73: GL tag expansion.
  have row_73 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_74)
  -- chapter_256_line_72: GL tag disintegration.
  have row_72 : (gl_implication21 N zero add) := by
    exact row_83.1.1.1.1.1.1.1.1.2
  -- chapter_256_line_71: GL tag expansion.
  have row_71 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_72)
  -- chapter_256_line_70: GL tag disintegration.
  have row_70 : (gl_implication22 N zero add) := by
    exact row_83.1.1.1.1.1.1.1.2
  -- chapter_256_line_69: GL tag expansion.
  have row_69 : (∀ («ã» : α) («c̃» : α), ((«ã» = «c̃») → ((N «ã») → ((N «c̃») → (add «ã» zero «c̃»))))) := by
    simpa only [gl_implication22] using (row_70)
  -- chapter_256_line_68: GL tag disintegration.
  have row_68 : (gl_implication23 N succ add) := by
    exact row_83.1.1.1.1.1.1.2
  -- chapter_256_line_67: GL tag expansion.
  have row_67 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («d̃» : α), ((add «ã» «ỹ» «d̃») → (succ «c̃» «d̃»))))))))) := by
    simpa only [gl_implication23] using (row_68)
  -- chapter_256_line_66: GL tag disintegration.
  have row_66 : (gl_implication9 N zero succ) := by
    exact row_83.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_256_line_65: GL tag expansion.
  have row_65 : (∀ («x̃» : α), ((N «x̃») → (¬ (succ «x̃» zero)))) := by
    simpa only [gl_implication9] using (row_66)
  -- chapter_256_line_64: GL tag task formulation.
  have row_64 : (succ x y) := by
    exact premise_1
  -- chapter_256_line_63: GL tag task formulation.
  have row_63 : (gl_sequence N add zero y f) := by
    exact premise_2
  -- chapter_256_line_62: GL tag task formulation.
  have row_62 : (gl_sequence N add zero x f) := by
    exact reductio
  -- chapter_256_line_61: GL tag expansion.
  have row_61 : (¬ (∀ (X : GLSet α), ((gl_interval N add zero y X) → (¬ (gl_fXY f X N))))) := by
    simpa only [gl_sequence] using (row_63)
  have exists_row_61 : ∃ (X : GLSet α), ((gl_interval N add zero y X) ∧ (gl_fXY f X N)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_61
      intro X counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨X, counterexample_premise_0, counterexample_head⟩
  obtain ⟨X, witness_row_61⟩ := exists_row_61
  -- chapter_256_line_60: GL tag disintegration.
  have row_60 : (gl_fXY f X N) := by
    exact witness_row_61.2
  -- chapter_256_line_59: GL tag disintegration.
  have row_59 : (gl_interval N add zero y X) := by
    exact witness_row_61.1
  -- chapter_256_line_58: GL tag expansion.
  have row_58 : (((((gl_implication41 X N add zero) ∧ (gl_implication42 X N add y)) ∧ (gl_implication43 N add zero y X)) ∧ (N zero)) ∧ (N y)) := by
    simpa only [gl_interval] using (row_59)
  -- chapter_256_line_57: GL tag disintegration.
  have row_57 : (N y) := by
    exact row_58.2
  -- chapter_256_line_56: GL tag theorem.
  have row_56 := gauss_source_126 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_256_line_55: GL tag implication.
  have row_55 : (gl_interval N add zero x X) := by
    apply row_56
    exact row_60
    exact row_62
  -- chapter_256_line_54: GL tag expansion.
  have row_54 : (¬ (∀ (Y : GLSet α), ((gl_interval N add zero x Y) → (¬ (gl_fXY f Y N))))) := by
    simpa only [gl_sequence] using (row_62)
  have exists_row_54 : ∃ (Y : GLSet α), ((gl_interval N add zero x Y) ∧ (gl_fXY f Y N)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_54
      intro Y counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨Y, counterexample_premise_0, counterexample_head⟩
  obtain ⟨Y, witness_row_54⟩ := exists_row_54
  -- chapter_256_line_53: GL tag disintegration.
  have row_53 : (gl_interval N add zero x Y) := by
    exact witness_row_54.1
  -- chapter_256_line_52: GL tag expansion.
  have row_52 : (((((gl_implication41 Y N add zero) ∧ (gl_implication42 Y N add x)) ∧ (gl_implication43 N add zero x Y)) ∧ (N zero)) ∧ (N x)) := by
    simpa only [gl_interval] using (row_53)
  -- chapter_256_line_51: GL tag disintegration.
  have row_51 : (N zero) := by
    exact row_52.1.2
  -- chapter_256_line_50: GL tag disintegration.
  have row_50 : (N x) := by
    exact row_52.2
  -- chapter_256_line_49: GL tag implication.
  have row_49 : (¬ (succ zero zero)) := by
    apply row_65
    exact row_51
  -- chapter_256_line_48: GL tag implication.
  have row_48 : (gl_existence1 N x zero add) := by
    apply row_73
    exact row_50
    exact row_51
  -- chapter_256_line_47: GL tag expansion.
  have row_47 : (¬ (∀ (z : α), ((N z) → (¬ (add x zero z))))) := by
    simpa only [gl_existence1] using (row_48)
  have exists_row_47 : ∃ (z : α), ((N z) ∧ (add x zero z)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_47
      intro z counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨z, counterexample_premise_0, counterexample_head⟩
  obtain ⟨z, witness_row_47⟩ := exists_row_47
  -- chapter_256_line_46: GL tag disintegration.
  have row_46 : (add x zero z) := by
    exact witness_row_47.2
  -- chapter_256_line_45: GL tag implication.
  have row_45 : (x = z) := by
    apply row_71
    exact row_50
    exact row_46
  -- chapter_256_line_44: GL tag expansion.
  have row_44 : (((((gl_implication41 X N add zero) ∧ (gl_implication42 X N add x)) ∧ (gl_implication43 N add zero x X)) ∧ (N zero)) ∧ (N x)) := by
    simpa only [gl_interval] using (row_55)
  -- chapter_256_line_43: GL tag disintegration.
  have row_43 : (gl_implication42 X N add x) := by
    exact row_44.1.1.1.2
  -- chapter_256_line_42: GL tag expansion.
  have row_42 : (∀ («ñ» : α), ((X «ñ») → (gl_preorder N add «ñ» x))) := by
    simpa only [gl_implication42] using (row_43)
  -- chapter_256_line_41: GL tag variable copy.
  have row_41 : (y = y) := by
    rfl
  -- chapter_256_line_40: GL tag equality1.
  have row_40 : (N y) := by
    have equality_source := row_57
    have equality_step_1 := row_41
    revert equality_source
    revert equality_step_1
    generalize y = equality_name_1
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_256_line_39: GL tag implication.
  have row_39 : (add y zero y) := by
    apply row_69
    exact row_41
    exact row_57
    exact row_40
  -- chapter_256_line_38: GL tag symmetry of equality.
  have row_38 : (y = y) := by
    exact Eq.symm row_41
  -- chapter_256_line_37: GL tag equality1.
  have row_37 : (add y zero y) := by
    have equality_source := row_39
    have equality_step_1 := row_38
    revert equality_source
    revert equality_step_1
    generalize y = equality_name_1
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_256_line_36: GL tag implication.
  have row_36 : (add y zero y) := by
    apply row_69
    exact row_38
    exact row_40
    exact row_57
  -- chapter_256_line_35: GL tag theorem.
  have row_35 := gauss_source_121 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_256_line_34: GL tag implication.
  have row_34 : (X y) := by
    apply row_35
    exact row_59
  -- chapter_256_line_33: GL tag equality1.
  have row_33 : (X y) := by
    have equality_source := row_34
    have equality_step_1 := row_41
    revert equality_source
    revert equality_step_1
    generalize y = equality_name_1
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_256_line_32: GL tag implication.
  have row_32 : (gl_preorder N add y x) := by
    apply row_42
    exact row_33
  -- chapter_256_line_31: GL tag implication.
  have row_31 : (gl_preorder N add y x) := by
    apply row_42
    exact row_34
  -- chapter_256_line_30: GL tag expansion for integration.
  have row_30 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_256_line_29_rule: GL tag reformulation for integration and.
  have row_29_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_256_line_29: GL tag reformulation for integration and.
  have row_29 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_29_rule
  -- chapter_256_line_28: GL tag expansion.
  have row_28 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_29)
  -- chapter_256_line_27: GL tag implication.
  have row_27 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_28
    exact row_84
    exact row_85
  have rule_row_26 := peano_source_044 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_256_line_26: GL tag implication.
  have row_26 : (add x one y) := by
    apply rule_row_26
    exact row_64
  -- chapter_256_line_25: GL tag implication grouping.
  have row_25 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (gl_and20 «x̃» N «ỹ» N))) := by
    have auxiliary_source_1 := row_77
    have auxiliary_source_2 := row_79
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_premise
    exact ⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise)⟩
  -- chapter_256_line_24: GL tag implication.
  have row_24 : (gl_and20 zero N one N) := by
    apply row_25
    exact row_85
  -- chapter_256_line_23: GL tag expansion.
  have row_23 : ((N zero) ∧ (N one)) := by
    simpa only [gl_and20] using (row_24)
  -- chapter_256_line_22: GL tag disintegration.
  have row_22 : (N one) := by
    exact row_23.2
  -- chapter_256_line_21: GL tag expansion for integration.
  have row_21 : ((gl_preorder N add x y) ↔ (¬ (∀ (c : α), ((N c) → (¬ (add x c y)))))) := by
    exact Iff.rfl
  -- chapter_256_line_20_rule: GL tag reformulation for integration >[bound].
  have row_20_rule : (∀ (cr20_1 : α), ((N cr20_1) → ((add x cr20_1 y) → (gl_preorder N add x y)))) := by
    intro cr20_1
    intro integration_premise_1
    intro integration_premise_2
    apply (row_21).2
    intro universal_counterexample
    exact universal_counterexample cr20_1 integration_premise_1 integration_premise_2
  -- chapter_256_line_20: GL tag reformulation for integration >[bound].
  have row_20 : (gl_implication39 N x y add) := by
    simpa only [gl_implication39] using row_20_rule
  -- chapter_256_line_19: GL tag expansion.
  have row_19 : (∀ (b : α), ((N b) → ((add x b y) → (gl_preorder N add x y)))) := by
    simpa only [gl_implication39] using (row_20)
  -- chapter_256_line_18: GL tag implication.
  have row_18 : (gl_preorder N add x y) := by
    apply row_19
    exact row_22
    exact row_26
  have rule_row_17 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_256_line_17: GL tag implication.
  have row_17 : (x = y) := by
    apply rule_row_17
    exact row_18
    exact row_31
  have rule_row_16 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_256_line_16: GL tag implication.
  have row_16 : (y = x) := by
    apply rule_row_16
    exact row_31
    exact row_18
  -- chapter_256_line_15: GL tag equality1.
  have row_15 : (succ y x) := by
    have equality_source := row_64
    have equality_step_1 := row_16
    have equality_step_2 := row_17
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
  -- chapter_256_line_14: GL tag equality1.
  have row_14 : (gl_preorder N add x y) := by
    have equality_source := row_18
    have equality_step_1 := row_41
    revert equality_source
    revert equality_step_1
    generalize y = equality_name_1
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  have rule_row_13 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_256_line_13: GL tag implication.
  have row_13 : (x = y) := by
    apply rule_row_13
    exact row_14
    exact row_32
  -- chapter_256_line_12: GL tag equality1.
  have row_12 : (gl_preorder N add z y) := by
    have equality_source := row_18
    have equality_step_1 := row_45
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize z = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_256_line_11: GL tag equality1.
  have row_11 : (gl_preorder N add y z) := by
    have equality_source := row_31
    have equality_step_1 := row_45
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize z = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  have rule_row_10 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_256_line_10: GL tag implication.
  have row_10 : (y = z) := by
    apply rule_row_10
    exact row_11
    exact row_12
  -- chapter_256_line_9: GL tag equality1.
  have row_9 : (add y one z) := by
    have equality_source := row_26
    have equality_step_1 := row_10
    have equality_step_2 := row_13
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize y = equality_name_1
    generalize z = equality_name_2
    generalize x = equality_name_3
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_256_line_8: GL tag implication.
  have row_8 : (succ y z) := by
    apply row_67
    exact row_51
    exact row_85
    exact row_36
    exact row_9
  have rule_row_7 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_256_line_7: GL tag implication.
  have row_7 : (z = y) := by
    apply rule_row_7
    exact row_12
    exact row_11
  -- chapter_256_line_6: GL tag equality1.
  have row_6 : (add y zero x) := by
    have equality_source := row_37
    have equality_step_1 := row_16
    revert equality_source
    revert equality_step_1
    generalize y = equality_name_1
    generalize x = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  have rule_row_5 := peano_source_020 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_256_line_5: GL tag implication.
  have row_5 : (zero = y) := by
    apply rule_row_5
    exact row_15
    exact row_6
  -- chapter_256_line_4: GL tag symmetry of equality.
  have row_4 : (y = zero) := by
    exact Eq.symm row_5
  -- chapter_256_line_3: GL tag equality2.
  have row_3 : (z = zero) := by
    exact Eq.trans row_7 row_4
  -- chapter_256_line_2: GL tag equality1.
  have row_2 : (succ zero zero) := by
    have equality_source := row_8
    have equality_step_1 := row_4
    have equality_step_2 := row_3
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize y = equality_name_1
    generalize zero = equality_name_2
    generalize z = equality_name_3
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_256_line_1: GL tag contradiction.
  have row_1 : (¬ (gl_sequence N add zero x f)) := by
    exact False.elim (row_49 row_2)
  exact row_1 reductio

theorem gauss_source_150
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
  -- chapter_264_line_79: GL tag task formulation.
  have row_79 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_264_line_78: GL tag expansion.
  have row_78 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_79)
  -- chapter_264_line_77: GL tag disintegration.
  have row_77 : (succ zero one) := by
    exact row_78.1.1.2
  -- chapter_264_line_76: GL tag disintegration.
  have row_76 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_78.1.1.1
  -- chapter_264_line_75: GL tag expansion.
  have row_75 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_76)
  -- chapter_264_line_74: GL tag disintegration.
  have row_74 : (gl_implication21 N zero add) := by
    exact row_75.1.1.1.1.1.1.1.1.2
  -- chapter_264_line_73: GL tag expansion.
  have row_73 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_74)
  -- chapter_264_line_72: GL tag disintegration.
  have row_72 : (gl_fXY succ N N) := by
    exact row_75.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_264_line_71: GL tag expansion.
  have row_71 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_72)
  -- chapter_264_line_70: GL tag disintegration.
  have row_70 : (gl_implication1 succ N) := by
    exact row_71.1.1.2
  -- chapter_264_line_69: GL tag expansion.
  have row_69 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_70)
  -- chapter_264_line_68: GL tag disintegration.
  have row_68 : (gl_implication0 succ N) := by
    exact row_71.1.1.1
  -- chapter_264_line_67: GL tag expansion.
  have row_67 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_68)
  -- chapter_264_line_66: GL tag disintegration.
  have row_66 : (gl_fXYZ add N N N) := by
    exact row_75.1.1.1.1.1.1.1.1.1.2
  -- chapter_264_line_65: GL tag expansion.
  have row_65 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_66)
  -- chapter_264_line_64: GL tag disintegration.
  have row_64 : (gl_implication18 N N N add) := by
    exact row_65.1.2
  -- chapter_264_line_63: GL tag expansion.
  have row_63 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_64)
  -- chapter_264_line_62: GL tag disintegration.
  have row_62 : (gl_implication23 N succ add) := by
    exact row_75.1.1.1.1.1.1.2
  -- chapter_264_line_61: GL tag expansion.
  have row_61 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («d̃» : α), ((add «ã» «ỹ» «d̃») → (succ «c̃» «d̃»))))))))) := by
    simpa only [gl_implication23] using (row_62)
  -- chapter_264_line_60: GL tag disintegration.
  have row_60 : (gl_implication9 N zero succ) := by
    exact row_75.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_264_line_59: GL tag expansion.
  have row_59 : (∀ («x̃» : α), ((N «x̃») → (¬ (succ «x̃» zero)))) := by
    simpa only [gl_implication9] using (row_60)
  -- chapter_264_line_58: GL tag task formulation.
  have row_58 : (succ x y) := by
    exact premise_1
  -- chapter_264_line_57: GL tag task formulation.
  have row_57 : (gl_limitSet N add M zero L) := by
    exact premise_2
  -- chapter_264_line_56: GL tag task formulation.
  have row_56 : (gl_interval N add zero y L) := by
    exact premise_3
  -- chapter_264_line_55: GL tag task formulation.
  have row_55 : (gl_interval N add zero x M) := by
    exact reductio
  -- chapter_264_line_54: GL tag expansion.
  have row_54 : (((gl_subset L M) ∧ (gl_implication42 L N add zero)) ∧ (gl_implication79 M N add zero L)) := by
    simpa only [gl_limitSet] using (row_57)
  -- chapter_264_line_53: GL tag disintegration.
  have row_53 : (gl_implication42 L N add zero) := by
    exact row_54.1.2
  -- chapter_264_line_52: GL tag expansion.
  have row_52 : (∀ («ñ» : α), ((L «ñ») → (gl_preorder N add «ñ» zero))) := by
    simpa only [gl_implication42] using (row_53)
  -- chapter_264_line_51: GL tag theorem.
  have row_51 := gauss_source_121 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_264_line_50: GL tag implication.
  have row_50 : (L y) := by
    apply row_51
    exact row_56
  -- chapter_264_line_49: GL tag implication.
  have row_49 : (gl_preorder N add y zero) := by
    apply row_52
    exact row_50
  -- chapter_264_line_48: GL tag implication.
  have row_48 : (M x) := by
    apply row_51
    exact row_55
  -- chapter_264_line_47: GL tag expansion.
  have row_47 : (((((gl_implication41 M N add zero) ∧ (gl_implication42 M N add x)) ∧ (gl_implication43 N add zero x M)) ∧ (N zero)) ∧ (N x)) := by
    simpa only [gl_interval] using (row_55)
  -- chapter_264_line_46: GL tag disintegration.
  have row_46 : (gl_implication41 M N add zero) := by
    exact row_47.1.1.1.1
  -- chapter_264_line_45: GL tag expansion.
  have row_45 : (∀ («m̃» : α), ((M «m̃») → (gl_preorder N add zero «m̃»))) := by
    simpa only [gl_implication41] using (row_46)
  -- chapter_264_line_44: GL tag disintegration.
  have row_44 : (N zero) := by
    exact row_47.1.2
  -- chapter_264_line_43: GL tag disintegration.
  have row_43 : (N x) := by
    exact row_47.2
  -- chapter_264_line_42: GL tag implication.
  have row_42 : (gl_preorder N add zero x) := by
    apply row_45
    exact row_48
  -- chapter_264_line_41: GL tag implication.
  have row_41 : (¬ (succ zero zero)) := by
    apply row_59
    exact row_44
  -- chapter_264_line_40: GL tag implication.
  have row_40 : (gl_existence1 N x zero add) := by
    apply row_63
    exact row_43
    exact row_44
  -- chapter_264_line_39: GL tag expansion.
  have row_39 : (¬ (∀ (z : α), ((N z) → (¬ (add x zero z))))) := by
    simpa only [gl_existence1] using (row_40)
  have exists_row_39 : ∃ (z : α), ((N z) ∧ (add x zero z)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_39
      intro z counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨z, counterexample_premise_0, counterexample_head⟩
  obtain ⟨z, witness_row_39⟩ := exists_row_39
  -- chapter_264_line_38: GL tag disintegration.
  have row_38 : (add x zero z) := by
    exact witness_row_39.2
  -- chapter_264_line_37: GL tag implication.
  have row_37 : (x = z) := by
    apply row_73
    exact row_43
    exact row_38
  -- chapter_264_line_36: GL tag anchor handling.
  have row_36 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact row_79
  -- chapter_264_line_35: GL tag theorem.
  have row_35 := gauss_source_149 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_264_line_34: GL tag implication.
  have row_34 : (gl_preorder N add y x) := by
    apply row_35
    exact row_49
    exact row_42
  -- chapter_264_line_33: GL tag expansion for integration.
  have row_33 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_264_line_32_rule: GL tag reformulation for integration and.
  have row_32_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_264_line_32: GL tag reformulation for integration and.
  have row_32 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_32_rule
  -- chapter_264_line_31: GL tag expansion.
  have row_31 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_32)
  -- chapter_264_line_30: GL tag implication.
  have row_30 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_31
    exact row_76
    exact row_77
  have rule_row_29 := peano_source_044 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_264_line_29: GL tag implication.
  have row_29 : (add x one y) := by
    apply rule_row_29
    exact row_58
  -- chapter_264_line_28: GL tag implication grouping.
  have row_28 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (gl_and20 «x̃» N «ỹ» N))) := by
    have auxiliary_source_1 := row_67
    have auxiliary_source_2 := row_69
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_premise
    exact ⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise)⟩
  -- chapter_264_line_27: GL tag implication.
  have row_27 : (gl_and20 zero N one N) := by
    apply row_28
    exact row_77
  -- chapter_264_line_26: GL tag expansion.
  have row_26 : ((N zero) ∧ (N one)) := by
    simpa only [gl_and20] using (row_27)
  -- chapter_264_line_25: GL tag disintegration.
  have row_25 : (N one) := by
    exact row_26.2
  -- chapter_264_line_24: GL tag expansion for integration.
  have row_24 : ((gl_preorder N add x y) ↔ (¬ (∀ (c : α), ((N c) → (¬ (add x c y)))))) := by
    exact Iff.rfl
  -- chapter_264_line_23_rule: GL tag reformulation for integration >[bound].
  have row_23_rule : (∀ (cr23_1 : α), ((N cr23_1) → ((add x cr23_1 y) → (gl_preorder N add x y)))) := by
    intro cr23_1
    intro integration_premise_1
    intro integration_premise_2
    apply (row_24).2
    intro universal_counterexample
    exact universal_counterexample cr23_1 integration_premise_1 integration_premise_2
  -- chapter_264_line_23: GL tag reformulation for integration >[bound].
  have row_23 : (gl_implication39 N x y add) := by
    simpa only [gl_implication39] using row_23_rule
  -- chapter_264_line_22: GL tag expansion.
  have row_22 : (∀ (b : α), ((N b) → ((add x b y) → (gl_preorder N add x y)))) := by
    simpa only [gl_implication39] using (row_23)
  -- chapter_264_line_21: GL tag implication.
  have row_21 : (gl_preorder N add x y) := by
    apply row_22
    exact row_25
    exact row_29
  have rule_row_20 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_264_line_20: GL tag implication.
  have row_20 : (y = x) := by
    apply rule_row_20
    exact row_34
    exact row_21
  have rule_row_19 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_264_line_19: GL tag implication.
  have row_19 : (x = y) := by
    apply rule_row_19
    exact row_21
    exact row_34
  -- chapter_264_line_18: GL tag equality1.
  have row_18 : (succ y x) := by
    have equality_source := row_58
    have equality_step_1 := row_20
    have equality_step_2 := row_19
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
  -- chapter_264_line_17: GL tag equality1.
  have row_17 : (gl_interval N add zero z M) := by
    have equality_source := row_55
    have equality_step_1 := row_37
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize z = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_264_line_16: GL tag implication.
  have row_16 : (M z) := by
    apply row_51
    exact row_17
  -- chapter_264_line_15: GL tag implication.
  have row_15 : (gl_preorder N add zero z) := by
    apply row_45
    exact row_16
  -- chapter_264_line_14: GL tag implication.
  have row_14 : (gl_preorder N add y z) := by
    apply row_35
    exact row_49
    exact row_15
  -- chapter_264_line_13: GL tag equality1.
  have row_13 : (gl_preorder N add z y) := by
    have equality_source := row_21
    have equality_step_1 := row_37
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize z = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  have rule_row_12 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_264_line_12: GL tag implication.
  have row_12 : (y = z) := by
    apply rule_row_12
    exact row_14
    exact row_13
  -- chapter_264_line_11: GL tag equality1.
  have row_11 : (add y one z) := by
    have equality_source := row_29
    have equality_step_1 := row_12
    have equality_step_2 := row_19
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize y = equality_name_1
    generalize z = equality_name_2
    generalize x = equality_name_3
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  have rule_row_10 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_264_line_10: GL tag implication.
  have row_10 : (z = y) := by
    apply rule_row_10
    exact row_13
    exact row_14
  -- chapter_264_line_9: GL tag symmetry of equality.
  have row_9 : (z = x) := by
    exact Eq.symm row_37
  -- chapter_264_line_8: GL tag equality1.
  have row_8 : (add y zero x) := by
    have equality_source := row_38
    have equality_step_1 := row_19
    have equality_step_2 := row_9
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize x = equality_name_1
    generalize y = equality_name_2
    generalize z = equality_name_3
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_264_line_7: GL tag implication.
  have row_7 : (succ x z) := by
    apply row_61
    exact row_44
    exact row_77
    exact row_8
    exact row_11
  have rule_row_6 := peano_source_020 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_264_line_6: GL tag implication.
  have row_6 : (zero = y) := by
    apply rule_row_6
    exact row_18
    exact row_8
  -- chapter_264_line_5: GL tag symmetry of equality.
  have row_5 : (y = zero) := by
    exact Eq.symm row_6
  -- chapter_264_line_4: GL tag equality2.
  have row_4 : (z = zero) := by
    exact Eq.trans row_10 row_5
  -- chapter_264_line_3: GL tag equality2.
  have row_3 : (x = zero) := by
    exact Eq.trans row_19 row_5
  -- chapter_264_line_2: GL tag equality1.
  have row_2 : (succ zero zero) := by
    have equality_source := row_7
    have equality_step_1 := row_3
    have equality_step_2 := row_4
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize x = equality_name_1
    generalize zero = equality_name_2
    generalize z = equality_name_3
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_264_line_1: GL tag contradiction.
  have row_1 : (¬ (gl_interval N add zero x M)) := by
    exact False.elim (row_41 row_2)
  exact row_1 reductio

theorem gauss_source_151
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
  -- chapter_265_line_91: GL tag task formulation.
  have row_91 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_265_line_90: GL tag expansion.
  have row_90 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_91)
  -- chapter_265_line_89: GL tag disintegration.
  have row_89 : (succ zero one) := by
    exact row_90.1.1.2
  -- chapter_265_line_88: GL tag disintegration.
  have row_88 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_90.1.1.1
  -- chapter_265_line_87: GL tag expansion.
  have row_87 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_88)
  -- chapter_265_line_86: GL tag disintegration.
  have row_86 : (gl_implication21 N zero add) := by
    exact row_87.1.1.1.1.1.1.1.1.2
  -- chapter_265_line_85: GL tag expansion.
  have row_85 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_86)
  -- chapter_265_line_84: GL tag disintegration.
  have row_84 : (gl_fXY succ N N) := by
    exact row_87.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_265_line_83: GL tag expansion.
  have row_83 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_84)
  -- chapter_265_line_82: GL tag disintegration.
  have row_82 : (gl_implication1 succ N) := by
    exact row_83.1.1.2
  -- chapter_265_line_81: GL tag expansion.
  have row_81 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_82)
  -- chapter_265_line_80: GL tag disintegration.
  have row_80 : (gl_implication0 succ N) := by
    exact row_83.1.1.1
  -- chapter_265_line_79: GL tag expansion.
  have row_79 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_80)
  -- chapter_265_line_78: GL tag disintegration.
  have row_78 : (gl_fXYZ add N N N) := by
    exact row_87.1.1.1.1.1.1.1.1.1.2
  -- chapter_265_line_77: GL tag expansion.
  have row_77 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_78)
  -- chapter_265_line_76: GL tag disintegration.
  have row_76 : (gl_implication19 N N add) := by
    exact row_77.2
  -- chapter_265_line_75: GL tag expansion.
  have row_75 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (∀ («c̃» : α), ((add «ã» «b̃» «c̃») → (∀ («d̃» : α), ((add «ã» «b̃» «d̃») → («c̃» = «d̃»))))))))) := by
    simpa only [gl_implication19] using (row_76)
  -- chapter_265_line_74: GL tag disintegration.
  have row_74 : (gl_implication18 N N N add) := by
    exact row_77.1.2
  -- chapter_265_line_73: GL tag expansion.
  have row_73 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_74)
  -- chapter_265_line_72: GL tag disintegration.
  have row_72 : (gl_implication23 N succ add) := by
    exact row_87.1.1.1.1.1.1.2
  -- chapter_265_line_71: GL tag expansion.
  have row_71 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («d̃» : α), ((add «ã» «ỹ» «d̃») → (succ «c̃» «d̃»))))))))) := by
    simpa only [gl_implication23] using (row_72)
  -- chapter_265_line_70: GL tag disintegration.
  have row_70 : (gl_implication9 N zero succ) := by
    exact row_87.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_265_line_69: GL tag expansion.
  have row_69 : (∀ («x̃» : α), ((N «x̃») → (¬ (succ «x̃» zero)))) := by
    simpa only [gl_implication9] using (row_70)
  -- chapter_265_line_68: GL tag task formulation.
  have row_68 : (succ x y) := by
    exact premise_1
  -- chapter_265_line_67: GL tag task formulation.
  have row_67 : (gl_limitSet N add M zero L) := by
    exact premise_2
  -- chapter_265_line_66: GL tag task formulation.
  have row_66 : (gl_interval N add zero x M) := by
    exact premise_3
  -- chapter_265_line_65: GL tag task formulation.
  have row_65 : (gl_interval N add zero y L) := by
    exact reductio
  -- chapter_265_line_64: GL tag expansion.
  have row_64 : (((gl_subset L M) ∧ (gl_implication42 L N add zero)) ∧ (gl_implication79 M N add zero L)) := by
    simpa only [gl_limitSet] using (row_67)
  -- chapter_265_line_63: GL tag disintegration.
  have row_63 : (gl_implication42 L N add zero) := by
    exact row_64.1.2
  -- chapter_265_line_62: GL tag expansion.
  have row_62 : (∀ («ñ» : α), ((L «ñ») → (gl_preorder N add «ñ» zero))) := by
    simpa only [gl_implication42] using (row_63)
  -- chapter_265_line_61: GL tag disintegration.
  have row_61 : (gl_subset L M) := by
    exact row_64.1.1
  -- chapter_265_line_60: GL tag expansion.
  have row_60 : (∀ («x̃» : α), ((L «x̃») → (M «x̃»))) := by
    simpa only [gl_subset] using (row_61)
  -- chapter_265_line_59: GL tag theorem.
  have row_59 := gauss_source_121 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_265_line_58: GL tag implication.
  have row_58 : (L y) := by
    apply row_59
    exact row_65
  -- chapter_265_line_57: GL tag implication.
  have row_57 : (M y) := by
    apply row_60
    exact row_58
  -- chapter_265_line_56: GL tag implication.
  have row_56 : (gl_preorder N add y zero) := by
    apply row_62
    exact row_58
  -- chapter_265_line_55: GL tag expansion for integration.
  have row_55 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_265_line_54_rule: GL tag reformulation for integration and.
  have row_54_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_265_line_54: GL tag reformulation for integration and.
  have row_54 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_54_rule
  -- chapter_265_line_53: GL tag expansion.
  have row_53 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_54)
  -- chapter_265_line_52: GL tag implication.
  have row_52 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_53
    exact row_88
    exact row_89
  have rule_row_51 := peano_source_044 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_265_line_51: GL tag implication.
  have row_51 : (add x one y) := by
    apply rule_row_51
    exact row_68
  -- chapter_265_line_50: GL tag implication grouping.
  have row_50 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (gl_and20 «x̃» N «ỹ» N))) := by
    have auxiliary_source_1 := row_79
    have auxiliary_source_2 := row_81
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_premise
    exact ⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise)⟩
  -- chapter_265_line_49: GL tag implication.
  have row_49 : (gl_and20 zero N one N) := by
    apply row_50
    exact row_89
  -- chapter_265_line_48: GL tag expansion.
  have row_48 : ((N zero) ∧ (N one)) := by
    simpa only [gl_and20] using (row_49)
  -- chapter_265_line_47: GL tag disintegration.
  have row_47 : (N one) := by
    exact row_48.2
  -- chapter_265_line_46: GL tag expansion for integration.
  have row_46 : ((gl_preorder N add x y) ↔ (¬ (∀ (c : α), ((N c) → (¬ (add x c y)))))) := by
    exact Iff.rfl
  -- chapter_265_line_45_rule: GL tag reformulation for integration >[bound].
  have row_45_rule : (∀ (cr45_1 : α), ((N cr45_1) → ((add x cr45_1 y) → (gl_preorder N add x y)))) := by
    intro cr45_1
    intro integration_premise_1
    intro integration_premise_2
    apply (row_46).2
    intro universal_counterexample
    exact universal_counterexample cr45_1 integration_premise_1 integration_premise_2
  -- chapter_265_line_45: GL tag reformulation for integration >[bound].
  have row_45 : (gl_implication39 N x y add) := by
    simpa only [gl_implication39] using row_45_rule
  -- chapter_265_line_44: GL tag expansion.
  have row_44 : (∀ (b : α), ((N b) → ((add x b y) → (gl_preorder N add x y)))) := by
    simpa only [gl_implication39] using (row_45)
  -- chapter_265_line_43: GL tag implication.
  have row_43 : (gl_preorder N add x y) := by
    apply row_44
    exact row_47
    exact row_51
  -- chapter_265_line_42: GL tag expansion.
  have row_42 : (((((gl_implication41 M N add zero) ∧ (gl_implication42 M N add x)) ∧ (gl_implication43 N add zero x M)) ∧ (N zero)) ∧ (N x)) := by
    simpa only [gl_interval] using (row_66)
  -- chapter_265_line_41: GL tag disintegration.
  have row_41 : (gl_implication42 M N add x) := by
    exact row_42.1.1.1.2
  -- chapter_265_line_40: GL tag expansion.
  have row_40 : (∀ («ñ» : α), ((M «ñ») → (gl_preorder N add «ñ» x))) := by
    simpa only [gl_implication42] using (row_41)
  -- chapter_265_line_39: GL tag disintegration.
  have row_39 : (N x) := by
    exact row_42.2
  -- chapter_265_line_38: GL tag disintegration.
  have row_38 : (gl_implication41 M N add zero) := by
    exact row_42.1.1.1.1
  -- chapter_265_line_37: GL tag expansion.
  have row_37 : (∀ («m̃» : α), ((M «m̃») → (gl_preorder N add zero «m̃»))) := by
    simpa only [gl_implication41] using (row_38)
  -- chapter_265_line_36: GL tag implication.
  have row_36 : (gl_preorder N add y x) := by
    apply row_40
    exact row_57
  have rule_row_35 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_265_line_35: GL tag implication.
  have row_35 : (y = x) := by
    apply rule_row_35
    exact row_36
    exact row_43
  have rule_row_34 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_265_line_34: GL tag implication.
  have row_34 : (x = y) := by
    apply rule_row_34
    exact row_43
    exact row_36
  -- chapter_265_line_33: GL tag equality1.
  have row_33 : (succ y x) := by
    have equality_source := row_68
    have equality_step_1 := row_35
    have equality_step_2 := row_34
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
  -- chapter_265_line_32: GL tag expansion.
  have row_32 : (((((gl_implication41 L N add zero) ∧ (gl_implication42 L N add y)) ∧ (gl_implication43 N add zero y L)) ∧ (N zero)) ∧ (N y)) := by
    simpa only [gl_interval] using (row_65)
  -- chapter_265_line_31: GL tag disintegration.
  have row_31 : (N zero) := by
    exact row_32.1.2
  -- chapter_265_line_30: GL tag implication.
  have row_30 : (gl_existence1 N x zero add) := by
    apply row_73
    exact row_39
    exact row_31
  -- chapter_265_line_29: GL tag expansion.
  have row_29 : (¬ (∀ (t : α), ((N t) → (¬ (add x zero t))))) := by
    simpa only [gl_existence1] using (row_30)
  have exists_row_29 : ∃ (t : α), ((N t) ∧ (add x zero t)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_29
      intro t counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨t, counterexample_premise_0, counterexample_head⟩
  obtain ⟨t, witness_row_29⟩ := exists_row_29
  -- chapter_265_line_28: GL tag disintegration.
  have row_28 : (add x zero t) := by
    exact witness_row_29.2
  -- chapter_265_line_27: GL tag expansion.
  have row_27 : (¬ (∀ (z : α), ((N z) → (¬ (add x zero z))))) := by
    simpa only [gl_existence1] using (row_30)
  have exists_row_27 : ∃ (z : α), ((N z) ∧ (add x zero z)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_27
      intro z counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨z, counterexample_premise_0, counterexample_head⟩
  obtain ⟨z, witness_row_27⟩ := exists_row_27
  -- chapter_265_line_26: GL tag disintegration.
  have row_26 : (add x zero z) := by
    exact witness_row_27.2
  -- chapter_265_line_25: GL tag implication.
  have row_25 : (t = z) := by
    apply row_75
    exact row_39
    exact row_31
    exact row_28
    exact row_26
  -- chapter_265_line_24: GL tag implication.
  have row_24 : (z = t) := by
    apply row_75
    exact row_39
    exact row_31
    exact row_26
    exact row_28
  -- chapter_265_line_23: GL tag implication.
  have row_23 : (x = t) := by
    apply row_85
    exact row_39
    exact row_28
  -- chapter_265_line_22: GL tag symmetry of equality.
  have row_22 : (t = x) := by
    exact Eq.symm row_23
  -- chapter_265_line_21: GL tag equality2.
  have row_21 : (z = x) := by
    exact Eq.trans row_24 row_22
  -- chapter_265_line_20: GL tag equality1.
  have row_20 : (add y zero x) := by
    have equality_source := row_26
    have equality_step_1 := row_34
    have equality_step_2 := row_21
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize x = equality_name_1
    generalize y = equality_name_2
    generalize z = equality_name_3
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  have rule_row_19 := peano_source_020 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_265_line_19: GL tag implication.
  have row_19 : (zero = y) := by
    apply rule_row_19
    exact row_33
    exact row_20
  -- chapter_265_line_18: GL tag equality2.
  have row_18 : (x = z) := by
    exact Eq.trans row_23 row_25
  -- chapter_265_line_17: GL tag equality1.
  have row_17 : (gl_interval N add zero z M) := by
    have equality_source := row_66
    have equality_step_1 := row_18
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize z = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_265_line_16: GL tag implication.
  have row_16 : (M z) := by
    apply row_59
    exact row_17
  -- chapter_265_line_15: GL tag implication.
  have row_15 : (gl_preorder N add zero z) := by
    apply row_37
    exact row_16
  -- chapter_265_line_14: GL tag anchor handling.
  have row_14 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact row_91
  -- chapter_265_line_13: GL tag theorem.
  have row_13 := gauss_source_149 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_265_line_12: GL tag implication.
  have row_12 : (gl_preorder N add y z) := by
    apply row_13
    exact row_56
    exact row_15
  -- chapter_265_line_11: GL tag equality1.
  have row_11 : (gl_preorder N add z y) := by
    have equality_source := row_43
    have equality_step_1 := row_18
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize z = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  have rule_row_10 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_265_line_10: GL tag implication.
  have row_10 : (y = z) := by
    apply rule_row_10
    exact row_12
    exact row_11
  -- chapter_265_line_9: GL tag equality1.
  have row_9 : (add y one z) := by
    have equality_source := row_51
    have equality_step_1 := row_10
    have equality_step_2 := row_34
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize y = equality_name_1
    generalize z = equality_name_2
    generalize x = equality_name_3
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_265_line_8: GL tag implication.
  have row_8 : (succ x z) := by
    apply row_71
    exact row_31
    exact row_89
    exact row_20
    exact row_9
  have rule_row_7 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_265_line_7: GL tag implication.
  have row_7 : (z = y) := by
    apply rule_row_7
    exact row_11
    exact row_12
  -- chapter_265_line_6: GL tag symmetry of equality.
  have row_6 : (y = zero) := by
    exact Eq.symm row_19
  -- chapter_265_line_5: GL tag equality2.
  have row_5 : (z = zero) := by
    exact Eq.trans row_7 row_6
  -- chapter_265_line_4: GL tag equality2.
  have row_4 : (x = zero) := by
    exact Eq.trans row_34 row_6
  -- chapter_265_line_3: GL tag equality1.
  have row_3 : (succ zero zero) := by
    have equality_source := row_8
    have equality_step_1 := row_4
    have equality_step_2 := row_5
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize x = equality_name_1
    generalize zero = equality_name_2
    generalize z = equality_name_3
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_265_line_2: GL tag implication.
  have row_2 : (¬ (succ zero zero)) := by
    apply row_69
    exact row_31
  -- chapter_265_line_1: GL tag contradiction.
  have row_1 : (¬ (gl_interval N add zero y L)) := by
    exact False.elim (row_2 row_3)
  exact row_1 reductio

theorem gauss_source_115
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
  have reformulationSource := gauss_source_114 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  have defined_output_totality : (∀ (M : GLSet α) (x : α), (gl_limitSet N add M x (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 x)))) := by
    simp only [gl_limitSet, gl_subset, gl_implication42, gl_implication79]
    intro M x
    exact ⟨⟨(fun x_1 definition_premise_0 => definition_premise_0.1), (fun x_1 definition_premise_0 => definition_premise_0.2)⟩, (fun x_1 definition_premise_0 definition_premise_1 => ⟨definition_premise_0, definition_premise_1⟩)⟩
  -- chapter_225_line_1: GL tag reformulated from.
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

theorem gauss_source_129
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
  have reformulationSource := gauss_source_128 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  have defined_output_totality : (∀ (M : GLSet α) (x : α), (gl_limitSet N add M x (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 x)))) := by
    simp only [gl_limitSet, gl_subset, gl_implication42, gl_implication79]
    intro M x
    exact ⟨⟨(fun x_1 definition_premise_0 => definition_premise_0.1), (fun x_1 definition_premise_0 => definition_premise_0.2)⟩, (fun x_1 definition_premise_0 definition_premise_1 => ⟨definition_premise_0, definition_premise_1⟩)⟩
  -- chapter_241_line_1: GL tag reformulated from.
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

theorem gauss_source_130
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
  -- chapter_242_line_46: GL tag task formulation.
  have row_46 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_242_line_45: GL tag expansion.
  have row_45 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_46)
  -- chapter_242_line_44: GL tag disintegration.
  have row_44 : (succ zero one) := by
    exact row_45.1.1.2
  -- chapter_242_line_43: GL tag disintegration.
  have row_43 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_45.1.1.1
  -- chapter_242_line_42: GL tag expansion.
  have row_42 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_43)
  -- chapter_242_line_41: GL tag disintegration.
  have row_41 : (gl_fXY succ N N) := by
    exact row_42.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_242_line_40: GL tag expansion.
  have row_40 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_41)
  -- chapter_242_line_39: GL tag disintegration.
  have row_39 : (gl_implication1 succ N) := by
    exact row_40.1.1.2
  -- chapter_242_line_38: GL tag expansion.
  have row_38 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_39)
  -- chapter_242_line_37: GL tag disintegration.
  have row_37 : (gl_implication0 succ N) := by
    exact row_40.1.1.1
  -- chapter_242_line_36: GL tag expansion.
  have row_36 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_37)
  -- chapter_242_line_35: GL tag task formulation.
  have row_35 : (succ x y) := by
    exact premise_1
  -- chapter_242_line_34: GL tag task formulation.
  have row_34 : (gl_limitSet N add M y L) := by
    exact premise_2
  -- chapter_242_line_33: GL tag task formulation.
  have row_33 : (gl_interval N add zero y L) := by
    exact premise_3
  -- chapter_242_line_32: GL tag task formulation.
  have row_32 : (gl_interval N add zero x M) := by
    exact reductio
  -- chapter_242_line_31: GL tag expansion for integration.
  have row_31 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_242_line_30_rule: GL tag reformulation for integration and.
  have row_30_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_242_line_30: GL tag reformulation for integration and.
  have row_30 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_30_rule
  -- chapter_242_line_29: GL tag expansion.
  have row_29 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_30)
  -- chapter_242_line_28: GL tag implication.
  have row_28 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_29
    exact row_43
    exact row_44
  -- chapter_242_line_27: GL tag implication grouping.
  have row_27 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (gl_and20 «x̃» N «ỹ» N))) := by
    have auxiliary_source_1 := row_36
    have auxiliary_source_2 := row_38
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_premise
    exact ⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise)⟩
  -- chapter_242_line_26: GL tag implication.
  have row_26 : (gl_and20 zero N one N) := by
    apply row_27
    exact row_44
  -- chapter_242_line_25: GL tag expansion.
  have row_25 : ((N zero) ∧ (N one)) := by
    simpa only [gl_and20] using (row_26)
  -- chapter_242_line_24: GL tag disintegration.
  have row_24 : (N one) := by
    exact row_25.2
  -- chapter_242_line_23: GL tag expansion for integration.
  have row_23 : ((gl_preorder N add x y) ↔ (¬ (∀ (c : α), ((N c) → (¬ (add x c y)))))) := by
    exact Iff.rfl
  -- chapter_242_line_22_rule: GL tag reformulation for integration >[bound].
  have row_22_rule : (∀ (cr22_1 : α), ((N cr22_1) → ((add x cr22_1 y) → (gl_preorder N add x y)))) := by
    intro cr22_1
    intro integration_premise_1
    intro integration_premise_2
    apply (row_23).2
    intro universal_counterexample
    exact universal_counterexample cr22_1 integration_premise_1 integration_premise_2
  -- chapter_242_line_22: GL tag reformulation for integration >[bound].
  have row_22 : (gl_implication39 N x y add) := by
    simpa only [gl_implication39] using row_22_rule
  -- chapter_242_line_21: GL tag expansion.
  have row_21 : (∀ (b : α), ((N b) → ((add x b y) → (gl_preorder N add x y)))) := by
    simpa only [gl_implication39] using (row_22)
  have rule_row_20 := peano_source_044 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_242_line_20: GL tag implication.
  have row_20 : (add x one y) := by
    apply rule_row_20
    exact row_35
  -- chapter_242_line_19: GL tag implication.
  have row_19 : (gl_preorder N add x y) := by
    apply row_21
    exact row_24
    exact row_20
  -- chapter_242_line_18: GL tag expansion.
  have row_18 : (((gl_subset L M) ∧ (gl_implication42 L N add y)) ∧ (gl_implication79 M N add y L)) := by
    simpa only [gl_limitSet] using (row_34)
  -- chapter_242_line_17: GL tag disintegration.
  have row_17 : (gl_subset L M) := by
    exact row_18.1.1
  -- chapter_242_line_16: GL tag expansion.
  have row_16 : (∀ («x̃» : α), ((L «x̃») → (M «x̃»))) := by
    simpa only [gl_subset] using (row_17)
  -- chapter_242_line_15: GL tag theorem.
  have row_15 := gauss_source_121 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_242_line_14: GL tag implication.
  have row_14 : (L y) := by
    apply row_15
    exact row_33
  -- chapter_242_line_13: GL tag implication.
  have row_13 : (M y) := by
    apply row_16
    exact row_14
  -- chapter_242_line_12: GL tag expansion.
  have row_12 : (((((gl_implication41 M N add zero) ∧ (gl_implication42 M N add x)) ∧ (gl_implication43 N add zero x M)) ∧ (N zero)) ∧ (N x)) := by
    simpa only [gl_interval] using (row_32)
  -- chapter_242_line_11: GL tag disintegration.
  have row_11 : (gl_implication42 M N add x) := by
    exact row_12.1.1.1.2
  -- chapter_242_line_10: GL tag expansion.
  have row_10 : (∀ («ñ» : α), ((M «ñ») → (gl_preorder N add «ñ» x))) := by
    simpa only [gl_implication42] using (row_11)
  -- chapter_242_line_9: GL tag implication.
  have row_9 : (gl_preorder N add y x) := by
    apply row_10
    exact row_13
  have rule_row_8 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_242_line_8: GL tag implication.
  have row_8 : (y = x) := by
    apply rule_row_8
    exact row_9
    exact row_19
  have rule_row_7 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_242_line_7: GL tag implication.
  have row_7 : (x = y) := by
    apply rule_row_7
    exact row_19
    exact row_9
  -- chapter_242_line_6: GL tag equality1.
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
  -- chapter_242_line_5: GL tag equality1.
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
  -- chapter_242_line_4: GL tag theorem.
  have row_4 := gauss_source_128 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_242_line_3: GL tag implication.
  have row_3 : (¬ (gl_interval N add zero x L)) := by
    apply row_4
    exact row_6
    exact row_34
    exact row_5
  -- chapter_242_line_2: GL tag equality1.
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
  -- chapter_242_line_1: GL tag contradiction.
  have row_1 : (¬ (gl_interval N add zero x M)) := by
    exact False.elim (row_2 row_33)
  exact row_1 reductio

theorem gauss_source_132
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
  -- chapter_246_line_45: GL tag task formulation.
  have row_45 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_246_line_44: GL tag expansion.
  have row_44 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_45)
  -- chapter_246_line_43: GL tag disintegration.
  have row_43 : (succ zero one) := by
    exact row_44.1.1.2
  -- chapter_246_line_42: GL tag disintegration.
  have row_42 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_44.1.1.1
  -- chapter_246_line_41: GL tag task formulation.
  have row_41 : (succ x y) := by
    exact premise_1
  -- chapter_246_line_40: GL tag task formulation.
  have row_40 : (gl_limitSet N add M y L) := by
    exact premise_2
  -- chapter_246_line_39: GL tag task formulation.
  have row_39 : (gl_interval N add zero y M) := by
    exact premise_3
  -- chapter_246_line_38: GL tag task formulation.
  have row_38 : (gl_interval N add zero x L) := by
    exact reductio
  -- chapter_246_line_37: GL tag expansion.
  have row_37 : (((gl_subset L M) ∧ (gl_implication42 L N add y)) ∧ (gl_implication79 M N add y L)) := by
    simpa only [gl_limitSet] using (row_40)
  -- chapter_246_line_36: GL tag disintegration.
  have row_36 : (gl_implication42 L N add y) := by
    exact row_37.1.2
  -- chapter_246_line_35: GL tag expansion.
  have row_35 : (∀ («ñ» : α), ((L «ñ») → (gl_preorder N add «ñ» y))) := by
    simpa only [gl_implication42] using (row_36)
  -- chapter_246_line_34: GL tag disintegration.
  have row_34 : (gl_subset L M) := by
    exact row_37.1.1
  -- chapter_246_line_33: GL tag expansion.
  have row_33 : (∀ («x̃» : α), ((L «x̃») → (M «x̃»))) := by
    simpa only [gl_subset] using (row_34)
  -- chapter_246_line_32: GL tag disintegration.
  have row_32 : (gl_implication79 M N add y L) := by
    exact row_37.2
  -- chapter_246_line_31: GL tag expansion.
  have row_31 : (∀ («ñ» : α), ((M «ñ») → ((gl_preorder N add «ñ» y) → (L «ñ»)))) := by
    simpa only [gl_implication79] using (row_32)
  -- chapter_246_line_30: GL tag implication grouping.
  have row_30 : (∀ («ñ» : α), ((L «ñ») → (gl_and22 «ñ» M N add y))) := by
    have auxiliary_source_1 := row_33
    have auxiliary_source_2 := row_35
    intro auxiliary_argument_1
    intro auxiliary_premise
    exact ⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_premise)⟩
  -- chapter_246_line_29: GL tag theorem.
  have row_29 := gauss_source_121 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_246_line_28: GL tag implication.
  have row_28 : (L x) := by
    apply row_29
    exact row_38
  -- chapter_246_line_27: GL tag implication.
  have row_27 : (gl_and22 x M N add y) := by
    apply row_30
    exact row_28
  -- chapter_246_line_26: GL tag implication.
  have row_26 : (M y) := by
    apply row_29
    exact row_39
  -- chapter_246_line_25: GL tag expansion.
  have row_25 : (((((gl_implication41 M N add zero) ∧ (gl_implication42 M N add y)) ∧ (gl_implication43 N add zero y M)) ∧ (N zero)) ∧ (N y)) := by
    simpa only [gl_interval] using (row_39)
  -- chapter_246_line_24: GL tag disintegration.
  have row_24 : (gl_implication42 M N add y) := by
    exact row_25.1.1.1.2
  -- chapter_246_line_23: GL tag expansion.
  have row_23 : (∀ («ñ» : α), ((M «ñ») → (gl_preorder N add «ñ» y))) := by
    simpa only [gl_implication42] using (row_24)
  -- chapter_246_line_22: GL tag implication.
  have row_22 : (gl_preorder N add y y) := by
    apply row_23
    exact row_26
  -- chapter_246_line_21: GL tag variable copy.
  have row_21 : (y = y) := by
    rfl
  -- chapter_246_line_20: GL tag equality1.
  have row_20 : (gl_preorder N add y y) := by
    have equality_source := row_22
    have equality_step_1 := row_21
    revert equality_source
    revert equality_step_1
    generalize y = equality_name_1
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_246_line_19: GL tag equality1.
  have row_19 : (M y) := by
    have equality_source := row_26
    have equality_step_1 := row_21
    revert equality_source
    revert equality_step_1
    generalize y = equality_name_1
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_246_line_18: GL tag implication.
  have row_18 : (L y) := by
    apply row_31
    exact row_19
    exact row_20
  -- chapter_246_line_17: GL tag symmetry of equality.
  have row_17 : (y = y) := by
    exact Eq.symm row_21
  -- chapter_246_line_16: GL tag equality1.
  have row_16 : (L y) := by
    have equality_source := row_18
    have equality_step_1 := row_17
    revert equality_source
    revert equality_step_1
    generalize y = equality_name_1
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_246_line_15: GL tag expansion.
  have row_15 : (((((gl_implication41 L N add zero) ∧ (gl_implication42 L N add x)) ∧ (gl_implication43 N add zero x L)) ∧ (N zero)) ∧ (N x)) := by
    simpa only [gl_interval] using (row_38)
  -- chapter_246_line_14: GL tag disintegration.
  have row_14 : (gl_implication42 L N add x) := by
    exact row_15.1.1.1.2
  -- chapter_246_line_13: GL tag expansion.
  have row_13 : (∀ («ñ» : α), ((L «ñ») → (gl_preorder N add «ñ» x))) := by
    simpa only [gl_implication42] using (row_14)
  -- chapter_246_line_12: GL tag implication.
  have row_12 : (gl_preorder N add y x) := by
    apply row_13
    exact row_16
  -- chapter_246_line_11: GL tag expansion for integration.
  have row_11 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_246_line_10_rule: GL tag reformulation for integration and.
  have row_10_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_246_line_10: GL tag reformulation for integration and.
  have row_10 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_10_rule
  -- chapter_246_line_9: GL tag expansion.
  have row_9 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_10)
  -- chapter_246_line_8: GL tag implication.
  have row_8 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_9
    exact row_42
    exact row_43
  -- chapter_246_line_7: GL tag expansion.
  have row_7 : ((M x) ∧ (gl_preorder N add x y)) := by
    simpa only [gl_and22] using (row_27)
  -- chapter_246_line_6: GL tag disintegration.
  have row_6 : (gl_preorder N add x y) := by
    exact row_7.2
  have rule_row_5 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_246_line_5: GL tag implication.
  have row_5 : (x = y) := by
    apply rule_row_5
    exact row_6
    exact row_12
  have rule_row_4 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_246_line_4: GL tag implication.
  have row_4 : (y = x) := by
    apply rule_row_4
    exact row_12
    exact row_6
  -- chapter_246_line_3: GL tag equality1.
  have row_3 : (succ y x) := by
    have equality_source := row_41
    have equality_step_1 := row_4
    have equality_step_2 := row_5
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
  -- chapter_246_line_2: GL tag theorem.
  have row_2 := gauss_source_128 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_246_line_1: GL tag implication.
  have row_1 : (¬ (gl_interval N add zero x L)) := by
    apply row_2
    exact row_3
    exact row_40
    exact row_39
  exact row_1 reductio

theorem gauss_source_135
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
  have reformulationSource := gauss_source_134 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  have defined_output_totality : (∀ (M : GLSet α) (x : α), (gl_limitSet N add M x (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 x)))) := by
    simp only [gl_limitSet, gl_subset, gl_implication42, gl_implication79]
    intro M x
    exact ⟨⟨(fun x_1 definition_premise_0 => definition_premise_0.1), (fun x_1 definition_premise_0 => definition_premise_0.2)⟩, (fun x_1 definition_premise_0 definition_premise_1 => ⟨definition_premise_0, definition_premise_1⟩)⟩
  -- chapter_249_line_1: GL tag reformulated from.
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

theorem gauss_source_137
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
  have reformulationSource := gauss_source_136 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  have defined_output_totality : (∀ (M : GLSet α), (gl_limitSet N add M one (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 one)))) := by
    simp only [gl_limitSet, gl_subset, gl_implication42, gl_implication79]
    intro M
    exact ⟨⟨(fun x_1 definition_premise_0 => definition_premise_0.1), (fun x_1 definition_premise_0 => definition_premise_0.2)⟩, (fun x_1 definition_premise_0 definition_premise_1 => ⟨definition_premise_0, definition_premise_1⟩)⟩
  -- chapter_251_line_1: GL tag reformulated from.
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

theorem gauss_source_139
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
  have reformulationSource := gauss_source_138 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  have defined_output_totality : (∀ (M : GLSet α), (gl_limitSet N add M two (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 two)))) := by
    simp only [gl_limitSet, gl_subset, gl_implication42, gl_implication79]
    intro M
    exact ⟨⟨(fun x_1 definition_premise_0 => definition_premise_0.1), (fun x_1 definition_premise_0 => definition_premise_0.2)⟩, (fun x_1 definition_premise_0 definition_premise_1 => ⟨definition_premise_0, definition_premise_1⟩)⟩
  -- chapter_253_line_1: GL tag reformulated from.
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

theorem gauss_source_140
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
  -- chapter_254_line_45: GL tag task formulation.
  have row_45 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_254_line_44: GL tag expansion.
  have row_44 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_45)
  -- chapter_254_line_43: GL tag disintegration.
  have row_43 : (succ zero one) := by
    exact row_44.1.1.2
  -- chapter_254_line_42: GL tag disintegration.
  have row_42 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_44.1.1.1
  -- chapter_254_line_41: GL tag expansion.
  have row_41 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_42)
  -- chapter_254_line_40: GL tag disintegration.
  have row_40 : (gl_fXY succ N N) := by
    exact row_41.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_254_line_39: GL tag expansion.
  have row_39 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_40)
  -- chapter_254_line_38: GL tag disintegration.
  have row_38 : (gl_implication1 succ N) := by
    exact row_39.1.1.2
  -- chapter_254_line_37: GL tag expansion.
  have row_37 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_38)
  -- chapter_254_line_36: GL tag disintegration.
  have row_36 : (gl_implication0 succ N) := by
    exact row_39.1.1.1
  -- chapter_254_line_35: GL tag expansion.
  have row_35 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_36)
  -- chapter_254_line_34: GL tag task formulation.
  have row_34 : (succ x y) := by
    exact premise_1
  -- chapter_254_line_33: GL tag task formulation.
  have row_33 : (gl_limitSet N add M y L) := by
    exact premise_2
  -- chapter_254_line_32: GL tag task formulation.
  have row_32 : (gl_interval N add zero x M) := by
    exact premise_3
  -- chapter_254_line_31: GL tag task formulation.
  have row_31 : (gl_interval N add zero y L) := by
    exact reductio
  -- chapter_254_line_30: GL tag expansion.
  have row_30 : (((gl_subset L M) ∧ (gl_implication42 L N add y)) ∧ (gl_implication79 M N add y L)) := by
    simpa only [gl_limitSet] using (row_33)
  -- chapter_254_line_29: GL tag disintegration.
  have row_29 : (gl_subset L M) := by
    exact row_30.1.1
  -- chapter_254_line_28: GL tag expansion.
  have row_28 : (∀ («x̃» : α), ((L «x̃») → (M «x̃»))) := by
    simpa only [gl_subset] using (row_29)
  -- chapter_254_line_27: GL tag theorem.
  have row_27 := gauss_source_121 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_254_line_26: GL tag implication.
  have row_26 : (L y) := by
    apply row_27
    exact row_31
  -- chapter_254_line_25: GL tag implication.
  have row_25 : (M y) := by
    apply row_28
    exact row_26
  -- chapter_254_line_24: GL tag expansion.
  have row_24 : (((((gl_implication41 M N add zero) ∧ (gl_implication42 M N add x)) ∧ (gl_implication43 N add zero x M)) ∧ (N zero)) ∧ (N x)) := by
    simpa only [gl_interval] using (row_32)
  -- chapter_254_line_23: GL tag disintegration.
  have row_23 : (gl_implication42 M N add x) := by
    exact row_24.1.1.1.2
  -- chapter_254_line_22: GL tag expansion.
  have row_22 : (∀ («ñ» : α), ((M «ñ») → (gl_preorder N add «ñ» x))) := by
    simpa only [gl_implication42] using (row_23)
  -- chapter_254_line_21: GL tag implication.
  have row_21 : (gl_preorder N add y x) := by
    apply row_22
    exact row_25
  -- chapter_254_line_20: GL tag expansion for integration.
  have row_20 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_254_line_19_rule: GL tag reformulation for integration and.
  have row_19_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_254_line_19: GL tag reformulation for integration and.
  have row_19 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_19_rule
  -- chapter_254_line_18: GL tag expansion.
  have row_18 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_19)
  -- chapter_254_line_17: GL tag implication.
  have row_17 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_18
    exact row_42
    exact row_43
  -- chapter_254_line_16: GL tag implication grouping.
  have row_16 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (gl_and20 «x̃» N «ỹ» N))) := by
    have auxiliary_source_1 := row_35
    have auxiliary_source_2 := row_37
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_premise
    exact ⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise)⟩
  -- chapter_254_line_15: GL tag implication.
  have row_15 : (gl_and20 zero N one N) := by
    apply row_16
    exact row_43
  -- chapter_254_line_14: GL tag expansion.
  have row_14 : ((N zero) ∧ (N one)) := by
    simpa only [gl_and20] using (row_15)
  -- chapter_254_line_13: GL tag disintegration.
  have row_13 : (N one) := by
    exact row_14.2
  -- chapter_254_line_12: GL tag expansion for integration.
  have row_12 : ((gl_preorder N add x y) ↔ (¬ (∀ (c : α), ((N c) → (¬ (add x c y)))))) := by
    exact Iff.rfl
  -- chapter_254_line_11_rule: GL tag reformulation for integration >[bound].
  have row_11_rule : (∀ (cr11_1 : α), ((N cr11_1) → ((add x cr11_1 y) → (gl_preorder N add x y)))) := by
    intro cr11_1
    intro integration_premise_1
    intro integration_premise_2
    apply (row_12).2
    intro universal_counterexample
    exact universal_counterexample cr11_1 integration_premise_1 integration_premise_2
  -- chapter_254_line_11: GL tag reformulation for integration >[bound].
  have row_11 : (gl_implication39 N x y add) := by
    simpa only [gl_implication39] using row_11_rule
  -- chapter_254_line_10: GL tag expansion.
  have row_10 : (∀ (b : α), ((N b) → ((add x b y) → (gl_preorder N add x y)))) := by
    simpa only [gl_implication39] using (row_11)
  have rule_row_9 := peano_source_044 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_254_line_9: GL tag implication.
  have row_9 : (add x one y) := by
    apply rule_row_9
    exact row_34
  -- chapter_254_line_8: GL tag implication.
  have row_8 : (gl_preorder N add x y) := by
    apply row_10
    exact row_13
    exact row_9
  have rule_row_7 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_254_line_7: GL tag implication.
  have row_7 : (y = x) := by
    apply rule_row_7
    exact row_21
    exact row_8
  have rule_row_6 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_254_line_6: GL tag implication.
  have row_6 : (x = y) := by
    apply rule_row_6
    exact row_8
    exact row_21
  -- chapter_254_line_5: GL tag equality1.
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
  -- chapter_254_line_4: GL tag equality1.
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
  -- chapter_254_line_3: GL tag theorem.
  have row_3 := gauss_source_128 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_254_line_2: GL tag implication.
  have row_2 : (¬ (gl_interval N add zero x L)) := by
    apply row_3
    exact row_5
    exact row_33
    exact row_4
  -- chapter_254_line_1: GL tag equality1.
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

theorem gauss_source_143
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
    : (∀ (x : α) (y : α), ((succ x y) → (∀ (f : GLBinaryRelation α) (g : GLBinaryRelation α), ((gl_limitSequence N add one f g) → ((gl_sequence N add zero y g) → (¬ (gl_sequence N add zero x f))))))) := by
  intro x
  intro y
  intro premise_1
  intro f
  intro g
  intro premise_2
  intro premise_3
  intro reductio
  -- chapter_257_line_64: GL tag task formulation.
  have row_64 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_257_line_63: GL tag expansion.
  have row_63 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_64)
  -- chapter_257_line_62: GL tag disintegration.
  have row_62 : (succ zero one) := by
    exact row_63.1.1.2
  -- chapter_257_line_61: GL tag disintegration.
  have row_61 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_63.1.1.1
  -- chapter_257_line_60: GL tag expansion.
  have row_60 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_61)
  -- chapter_257_line_59: GL tag disintegration.
  have row_59 : (gl_fXY succ N N) := by
    exact row_60.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_257_line_58: GL tag expansion.
  have row_58 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_59)
  -- chapter_257_line_57: GL tag disintegration.
  have row_57 : (gl_implication1 succ N) := by
    exact row_58.1.1.2
  -- chapter_257_line_56: GL tag expansion.
  have row_56 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_57)
  -- chapter_257_line_55: GL tag disintegration.
  have row_55 : (gl_implication0 succ N) := by
    exact row_58.1.1.1
  -- chapter_257_line_54: GL tag expansion.
  have row_54 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_55)
  -- chapter_257_line_53: GL tag task formulation.
  have row_53 : (succ x y) := by
    exact premise_1
  -- chapter_257_line_52: GL tag task formulation.
  have row_52 : (gl_limitSequence N add one f g) := by
    exact premise_2
  -- chapter_257_line_51: GL tag task formulation.
  have row_51 : (gl_sequence N add zero y g) := by
    exact premise_3
  -- chapter_257_line_50: GL tag task formulation.
  have row_50 : (gl_sequence N add zero x f) := by
    exact reductio
  -- chapter_257_line_49: GL tag expansion for integration.
  have row_49 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_257_line_48_rule: GL tag reformulation for integration and.
  have row_48_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_257_line_48: GL tag reformulation for integration and.
  have row_48 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_48_rule
  -- chapter_257_line_47: GL tag expansion.
  have row_47 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_48)
  -- chapter_257_line_46: GL tag implication.
  have row_46 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_47
    exact row_61
    exact row_62
  -- chapter_257_line_45: GL tag implication grouping.
  have row_45 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (gl_and20 «x̃» N «ỹ» N))) := by
    have auxiliary_source_1 := row_54
    have auxiliary_source_2 := row_56
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_premise
    exact ⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise)⟩
  -- chapter_257_line_44: GL tag implication.
  have row_44 : (gl_and20 zero N one N) := by
    apply row_45
    exact row_62
  -- chapter_257_line_43: GL tag expansion.
  have row_43 : ((N zero) ∧ (N one)) := by
    simpa only [gl_and20] using (row_44)
  -- chapter_257_line_42: GL tag disintegration.
  have row_42 : (N one) := by
    exact row_43.2
  -- chapter_257_line_41: GL tag expansion for integration.
  have row_41 : ((gl_preorder N add x y) ↔ (¬ (∀ (c : α), ((N c) → (¬ (add x c y)))))) := by
    exact Iff.rfl
  -- chapter_257_line_40_rule: GL tag reformulation for integration >[bound].
  have row_40_rule : (∀ (cr40_1 : α), ((N cr40_1) → ((add x cr40_1 y) → (gl_preorder N add x y)))) := by
    intro cr40_1
    intro integration_premise_1
    intro integration_premise_2
    apply (row_41).2
    intro universal_counterexample
    exact universal_counterexample cr40_1 integration_premise_1 integration_premise_2
  -- chapter_257_line_40: GL tag reformulation for integration >[bound].
  have row_40 : (gl_implication39 N x y add) := by
    simpa only [gl_implication39] using row_40_rule
  -- chapter_257_line_39: GL tag expansion.
  have row_39 : (∀ (b : α), ((N b) → ((add x b y) → (gl_preorder N add x y)))) := by
    simpa only [gl_implication39] using (row_40)
  have rule_row_38 := peano_source_044 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_257_line_38: GL tag implication.
  have row_38 : (add x one y) := by
    apply rule_row_38
    exact row_53
  -- chapter_257_line_37: GL tag implication.
  have row_37 : (gl_preorder N add x y) := by
    apply row_39
    exact row_42
    exact row_38
  -- chapter_257_line_36: GL tag expansion.
  have row_36 : (((gl_implication74 g N add one) ∧ (gl_implication75 g f)) ∧ (gl_implication76 N add one f g)) := by
    simpa only [gl_limitSequence] using (row_52)
  -- chapter_257_line_35: GL tag disintegration.
  have row_35 : (gl_implication75 g f) := by
    exact row_36.1.2
  -- chapter_257_line_34: GL tag expansion.
  have row_34 : (∀ («x̃» : α) («ỹ» : α), ((g «x̃» «ỹ») → (f «x̃» «ỹ»))) := by
    simpa only [gl_implication75] using (row_35)
  -- chapter_257_line_33: GL tag variable copy.
  have row_33 : (y = y) := by
    rfl
  -- chapter_257_line_32: GL tag equality1.
  have row_32 : (succ x y) := by
    have equality_source := row_53
    have equality_step_1 := row_33
    revert equality_source
    revert equality_step_1
    generalize y = equality_name_1
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_257_line_31: GL tag expansion.
  have row_31 : (¬ (∀ (Y : GLSet α), ((gl_interval N add zero y Y) → (¬ (gl_fXY g Y N))))) := by
    simpa only [gl_sequence] using (row_51)
  have exists_row_31 : ∃ (Y : GLSet α), ((gl_interval N add zero y Y) ∧ (gl_fXY g Y N)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_31
      intro Y counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨Y, counterexample_premise_0, counterexample_head⟩
  obtain ⟨Y, witness_row_31⟩ := exists_row_31
  -- chapter_257_line_30: GL tag disintegration.
  have row_30 : (gl_interval N add zero y Y) := by
    exact witness_row_31.1
  -- chapter_257_line_29: GL tag disintegration.
  have row_29 : (gl_fXY g Y N) := by
    exact witness_row_31.2
  -- chapter_257_line_28: GL tag expansion.
  have row_28 : ((((gl_implication0 g Y) ∧ (gl_implication1 g N)) ∧ (gl_implication6 Y N g)) ∧ (gl_implication7 Y g)) := by
    simpa only [gl_fXY] using (row_29)
  -- chapter_257_line_27: GL tag disintegration.
  have row_27 : (gl_implication6 Y N g) := by
    exact row_28.1.2
  -- chapter_257_line_26: GL tag expansion.
  have row_26 : (∀ («x̃» : α), ((Y «x̃») → (gl_existence0 N «x̃» g))) := by
    simpa only [gl_implication6] using (row_27)
  -- chapter_257_line_25: GL tag equality1.
  have row_25 : (gl_interval N add zero y Y) := by
    have equality_source := row_30
    have equality_step_1 := row_33
    revert equality_source
    revert equality_step_1
    generalize y = equality_name_1
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_257_line_24: GL tag theorem.
  have row_24 := gauss_source_120 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_257_line_23: GL tag implication.
  have row_23 : (gl_sequence N add zero y g) := by
    apply row_24
    exact row_29
    exact row_25
  -- chapter_257_line_22: GL tag theorem.
  have row_22 := gauss_source_142 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_257_line_21: GL tag implication.
  have row_21 : (¬ (gl_sequence N add zero x g)) := by
    apply row_22
    exact row_32
    exact row_23
  -- chapter_257_line_20: GL tag theorem.
  have row_20 := gauss_source_121 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_257_line_19: GL tag implication.
  have row_19 : (Y y) := by
    apply row_20
    exact row_30
  -- chapter_257_line_18: GL tag implication.
  have row_18 : (gl_existence0 N y g) := by
    apply row_26
    exact row_19
  -- chapter_257_line_17: GL tag expansion.
  have row_17 : (¬ (∀ (z : α), ((N z) → (¬ (g y z))))) := by
    simpa only [gl_existence0] using (row_18)
  have exists_row_17 : ∃ (z : α), ((N z) ∧ (g y z)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_17
      intro z counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨z, counterexample_premise_0, counterexample_head⟩
  obtain ⟨z, witness_row_17⟩ := exists_row_17
  -- chapter_257_line_16: GL tag disintegration.
  have row_16 : (g y z) := by
    exact witness_row_17.2
  -- chapter_257_line_15: GL tag implication.
  have row_15 : (f y z) := by
    apply row_34
    exact row_16
  -- chapter_257_line_14: GL tag expansion.
  have row_14 : (¬ (∀ (X : GLSet α), ((gl_interval N add zero x X) → (¬ (gl_fXY f X N))))) := by
    simpa only [gl_sequence] using (row_50)
  have exists_row_14 : ∃ (X : GLSet α), ((gl_interval N add zero x X) ∧ (gl_fXY f X N)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_14
      intro X counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨X, counterexample_premise_0, counterexample_head⟩
  obtain ⟨X, witness_row_14⟩ := exists_row_14
  -- chapter_257_line_13: GL tag disintegration.
  have row_13 : (gl_fXY f X N) := by
    exact witness_row_14.2
  -- chapter_257_line_12: GL tag expansion.
  have row_12 : ((((gl_implication0 f X) ∧ (gl_implication1 f N)) ∧ (gl_implication6 X N f)) ∧ (gl_implication7 X f)) := by
    simpa only [gl_fXY] using (row_13)
  -- chapter_257_line_11: GL tag disintegration.
  have row_11 : (gl_implication0 f X) := by
    exact row_12.1.1.1
  -- chapter_257_line_10: GL tag expansion.
  have row_10 : (∀ («x̃» : α) («ỹ» : α), ((f «x̃» «ỹ») → (X «x̃»))) := by
    simpa only [gl_implication0] using (row_11)
  -- chapter_257_line_9: GL tag disintegration.
  have row_9 : (gl_interval N add zero x X) := by
    exact witness_row_14.1
  -- chapter_257_line_8: GL tag expansion.
  have row_8 : (((((gl_implication41 X N add zero) ∧ (gl_implication42 X N add x)) ∧ (gl_implication43 N add zero x X)) ∧ (N zero)) ∧ (N x)) := by
    simpa only [gl_interval] using (row_9)
  -- chapter_257_line_7: GL tag disintegration.
  have row_7 : (gl_implication42 X N add x) := by
    exact row_8.1.1.1.2
  -- chapter_257_line_6: GL tag expansion.
  have row_6 : (∀ («ñ» : α), ((X «ñ») → (gl_preorder N add «ñ» x))) := by
    simpa only [gl_implication42] using (row_7)
  -- chapter_257_line_5: GL tag implication.
  have row_5 : (X y) := by
    apply row_10
    exact row_15
  -- chapter_257_line_4: GL tag implication.
  have row_4 : (gl_preorder N add y x) := by
    apply row_6
    exact row_5
  have rule_row_3 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_257_line_3: GL tag implication.
  have row_3 : (x = y) := by
    apply rule_row_3
    exact row_37
    exact row_4
  -- chapter_257_line_2: GL tag equality1.
  have row_2 : (¬ (gl_sequence N add zero y g)) := by
    have equality_source := row_21
    have equality_step_1 := row_3
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize y = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_257_line_1: GL tag contradiction.
  have row_1 : (¬ (gl_sequence N add zero x f)) := by
    exact False.elim (row_2 row_51)
  exact row_1 reductio

theorem gauss_source_146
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
    : (∀ (x : α) (y : α), ((succ x y) → (∀ (f : GLBinaryRelation α) (g : GLBinaryRelation α), ((gl_limitSequence N add two f g) → ((gl_sequence N add zero y g) → (¬ (gl_sequence N add zero x f))))))) := by
  intro x
  intro y
  intro premise_1
  intro f
  intro g
  intro premise_2
  intro premise_3
  intro reductio
  -- chapter_260_line_64: GL tag task formulation.
  have row_64 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_260_line_63: GL tag expansion.
  have row_63 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_64)
  -- chapter_260_line_62: GL tag disintegration.
  have row_62 : (succ zero one) := by
    exact row_63.1.1.2
  -- chapter_260_line_61: GL tag disintegration.
  have row_61 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_63.1.1.1
  -- chapter_260_line_60: GL tag expansion.
  have row_60 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_61)
  -- chapter_260_line_59: GL tag disintegration.
  have row_59 : (gl_fXY succ N N) := by
    exact row_60.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_260_line_58: GL tag expansion.
  have row_58 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_59)
  -- chapter_260_line_57: GL tag disintegration.
  have row_57 : (gl_implication1 succ N) := by
    exact row_58.1.1.2
  -- chapter_260_line_56: GL tag expansion.
  have row_56 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_57)
  -- chapter_260_line_55: GL tag disintegration.
  have row_55 : (gl_implication0 succ N) := by
    exact row_58.1.1.1
  -- chapter_260_line_54: GL tag expansion.
  have row_54 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_55)
  -- chapter_260_line_53: GL tag task formulation.
  have row_53 : (succ x y) := by
    exact premise_1
  -- chapter_260_line_52: GL tag task formulation.
  have row_52 : (gl_limitSequence N add two f g) := by
    exact premise_2
  -- chapter_260_line_51: GL tag task formulation.
  have row_51 : (gl_sequence N add zero y g) := by
    exact premise_3
  -- chapter_260_line_50: GL tag task formulation.
  have row_50 : (gl_sequence N add zero x f) := by
    exact reductio
  -- chapter_260_line_49: GL tag expansion for integration.
  have row_49 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_260_line_48_rule: GL tag reformulation for integration and.
  have row_48_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_260_line_48: GL tag reformulation for integration and.
  have row_48 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_48_rule
  -- chapter_260_line_47: GL tag expansion.
  have row_47 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_48)
  -- chapter_260_line_46: GL tag implication.
  have row_46 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_47
    exact row_61
    exact row_62
  -- chapter_260_line_45: GL tag implication grouping.
  have row_45 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (gl_and20 «x̃» N «ỹ» N))) := by
    have auxiliary_source_1 := row_54
    have auxiliary_source_2 := row_56
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_premise
    exact ⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise)⟩
  -- chapter_260_line_44: GL tag implication.
  have row_44 : (gl_and20 zero N one N) := by
    apply row_45
    exact row_62
  -- chapter_260_line_43: GL tag expansion.
  have row_43 : ((N zero) ∧ (N one)) := by
    simpa only [gl_and20] using (row_44)
  -- chapter_260_line_42: GL tag disintegration.
  have row_42 : (N one) := by
    exact row_43.2
  -- chapter_260_line_41: GL tag expansion for integration.
  have row_41 : ((gl_preorder N add x y) ↔ (¬ (∀ (c : α), ((N c) → (¬ (add x c y)))))) := by
    exact Iff.rfl
  -- chapter_260_line_40_rule: GL tag reformulation for integration >[bound].
  have row_40_rule : (∀ (cr40_1 : α), ((N cr40_1) → ((add x cr40_1 y) → (gl_preorder N add x y)))) := by
    intro cr40_1
    intro integration_premise_1
    intro integration_premise_2
    apply (row_41).2
    intro universal_counterexample
    exact universal_counterexample cr40_1 integration_premise_1 integration_premise_2
  -- chapter_260_line_40: GL tag reformulation for integration >[bound].
  have row_40 : (gl_implication39 N x y add) := by
    simpa only [gl_implication39] using row_40_rule
  -- chapter_260_line_39: GL tag expansion.
  have row_39 : (∀ (b : α), ((N b) → ((add x b y) → (gl_preorder N add x y)))) := by
    simpa only [gl_implication39] using (row_40)
  have rule_row_38 := peano_source_044 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_260_line_38: GL tag implication.
  have row_38 : (add x one y) := by
    apply rule_row_38
    exact row_53
  -- chapter_260_line_37: GL tag implication.
  have row_37 : (gl_preorder N add x y) := by
    apply row_39
    exact row_42
    exact row_38
  -- chapter_260_line_36: GL tag expansion.
  have row_36 : (((gl_implication74 g N add two) ∧ (gl_implication75 g f)) ∧ (gl_implication76 N add two f g)) := by
    simpa only [gl_limitSequence] using (row_52)
  -- chapter_260_line_35: GL tag disintegration.
  have row_35 : (gl_implication75 g f) := by
    exact row_36.1.2
  -- chapter_260_line_34: GL tag expansion.
  have row_34 : (∀ («x̃» : α) («ỹ» : α), ((g «x̃» «ỹ») → (f «x̃» «ỹ»))) := by
    simpa only [gl_implication75] using (row_35)
  -- chapter_260_line_33: GL tag variable copy.
  have row_33 : (y = y) := by
    rfl
  -- chapter_260_line_32: GL tag equality1.
  have row_32 : (succ x y) := by
    have equality_source := row_53
    have equality_step_1 := row_33
    revert equality_source
    revert equality_step_1
    generalize y = equality_name_1
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_260_line_31: GL tag expansion.
  have row_31 : (¬ (∀ (Y : GLSet α), ((gl_interval N add zero y Y) → (¬ (gl_fXY g Y N))))) := by
    simpa only [gl_sequence] using (row_51)
  have exists_row_31 : ∃ (Y : GLSet α), ((gl_interval N add zero y Y) ∧ (gl_fXY g Y N)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_31
      intro Y counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨Y, counterexample_premise_0, counterexample_head⟩
  obtain ⟨Y, witness_row_31⟩ := exists_row_31
  -- chapter_260_line_30: GL tag disintegration.
  have row_30 : (gl_interval N add zero y Y) := by
    exact witness_row_31.1
  -- chapter_260_line_29: GL tag disintegration.
  have row_29 : (gl_fXY g Y N) := by
    exact witness_row_31.2
  -- chapter_260_line_28: GL tag expansion.
  have row_28 : ((((gl_implication0 g Y) ∧ (gl_implication1 g N)) ∧ (gl_implication6 Y N g)) ∧ (gl_implication7 Y g)) := by
    simpa only [gl_fXY] using (row_29)
  -- chapter_260_line_27: GL tag disintegration.
  have row_27 : (gl_implication6 Y N g) := by
    exact row_28.1.2
  -- chapter_260_line_26: GL tag expansion.
  have row_26 : (∀ («x̃» : α), ((Y «x̃») → (gl_existence0 N «x̃» g))) := by
    simpa only [gl_implication6] using (row_27)
  -- chapter_260_line_25: GL tag equality1.
  have row_25 : (gl_interval N add zero y Y) := by
    have equality_source := row_30
    have equality_step_1 := row_33
    revert equality_source
    revert equality_step_1
    generalize y = equality_name_1
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_260_line_24: GL tag theorem.
  have row_24 := gauss_source_120 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_260_line_23: GL tag implication.
  have row_23 : (gl_sequence N add zero y g) := by
    apply row_24
    exact row_29
    exact row_25
  -- chapter_260_line_22: GL tag theorem.
  have row_22 := gauss_source_142 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_260_line_21: GL tag implication.
  have row_21 : (¬ (gl_sequence N add zero x g)) := by
    apply row_22
    exact row_32
    exact row_23
  -- chapter_260_line_20: GL tag theorem.
  have row_20 := gauss_source_121 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_260_line_19: GL tag implication.
  have row_19 : (Y y) := by
    apply row_20
    exact row_30
  -- chapter_260_line_18: GL tag implication.
  have row_18 : (gl_existence0 N y g) := by
    apply row_26
    exact row_19
  -- chapter_260_line_17: GL tag expansion.
  have row_17 : (¬ (∀ (z : α), ((N z) → (¬ (g y z))))) := by
    simpa only [gl_existence0] using (row_18)
  have exists_row_17 : ∃ (z : α), ((N z) ∧ (g y z)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_17
      intro z counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨z, counterexample_premise_0, counterexample_head⟩
  obtain ⟨z, witness_row_17⟩ := exists_row_17
  -- chapter_260_line_16: GL tag disintegration.
  have row_16 : (g y z) := by
    exact witness_row_17.2
  -- chapter_260_line_15: GL tag implication.
  have row_15 : (f y z) := by
    apply row_34
    exact row_16
  -- chapter_260_line_14: GL tag expansion.
  have row_14 : (¬ (∀ (X : GLSet α), ((gl_interval N add zero x X) → (¬ (gl_fXY f X N))))) := by
    simpa only [gl_sequence] using (row_50)
  have exists_row_14 : ∃ (X : GLSet α), ((gl_interval N add zero x X) ∧ (gl_fXY f X N)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_14
      intro X counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨X, counterexample_premise_0, counterexample_head⟩
  obtain ⟨X, witness_row_14⟩ := exists_row_14
  -- chapter_260_line_13: GL tag disintegration.
  have row_13 : (gl_fXY f X N) := by
    exact witness_row_14.2
  -- chapter_260_line_12: GL tag expansion.
  have row_12 : ((((gl_implication0 f X) ∧ (gl_implication1 f N)) ∧ (gl_implication6 X N f)) ∧ (gl_implication7 X f)) := by
    simpa only [gl_fXY] using (row_13)
  -- chapter_260_line_11: GL tag disintegration.
  have row_11 : (gl_implication0 f X) := by
    exact row_12.1.1.1
  -- chapter_260_line_10: GL tag expansion.
  have row_10 : (∀ («x̃» : α) («ỹ» : α), ((f «x̃» «ỹ») → (X «x̃»))) := by
    simpa only [gl_implication0] using (row_11)
  -- chapter_260_line_9: GL tag disintegration.
  have row_9 : (gl_interval N add zero x X) := by
    exact witness_row_14.1
  -- chapter_260_line_8: GL tag expansion.
  have row_8 : (((((gl_implication41 X N add zero) ∧ (gl_implication42 X N add x)) ∧ (gl_implication43 N add zero x X)) ∧ (N zero)) ∧ (N x)) := by
    simpa only [gl_interval] using (row_9)
  -- chapter_260_line_7: GL tag disintegration.
  have row_7 : (gl_implication42 X N add x) := by
    exact row_8.1.1.1.2
  -- chapter_260_line_6: GL tag expansion.
  have row_6 : (∀ («ñ» : α), ((X «ñ») → (gl_preorder N add «ñ» x))) := by
    simpa only [gl_implication42] using (row_7)
  -- chapter_260_line_5: GL tag implication.
  have row_5 : (X y) := by
    apply row_10
    exact row_15
  -- chapter_260_line_4: GL tag implication.
  have row_4 : (gl_preorder N add y x) := by
    apply row_6
    exact row_5
  have rule_row_3 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_260_line_3: GL tag implication.
  have row_3 : (x = y) := by
    apply rule_row_3
    exact row_37
    exact row_4
  -- chapter_260_line_2: GL tag equality1.
  have row_2 : (¬ (gl_sequence N add zero y g)) := by
    have equality_source := row_21
    have equality_step_1 := row_3
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize y = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_260_line_1: GL tag contradiction.
  have row_1 : (¬ (gl_sequence N add zero x f)) := by
    exact False.elim (row_2 row_51)
  exact row_1 reductio

theorem gauss_source_152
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
  have reformulationSource := gauss_source_151 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  have defined_output_totality : (∀ (M : GLSet α), (gl_limitSet N add M zero (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 zero)))) := by
    simp only [gl_limitSet, gl_subset, gl_implication42, gl_implication79]
    intro M
    exact ⟨⟨(fun x_1 definition_premise_0 => definition_premise_0.1), (fun x_1 definition_premise_0 => definition_premise_0.2)⟩, (fun x_1 definition_premise_0 definition_premise_1 => ⟨definition_premise_0, definition_premise_1⟩)⟩
  -- chapter_266_line_1: GL tag reformulated from.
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

theorem gauss_source_116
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
  -- chapter_226_line_70: GL tag task formulation.
  have row_70 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_226_line_69: GL tag task formulation.
  have row_69 : (succ x y) := by
    exact premise_1
  -- chapter_226_line_68: GL tag task formulation.
  have row_68 : (gl_limitSequence N add x f g) := by
    exact premise_2
  -- chapter_226_line_67: GL tag task formulation.
  have row_67 : (gl_sequence N add zero y f) := by
    exact premise_3
  -- chapter_226_line_66: GL tag theorem.
  have row_66 := gauss_source_115 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_226_line_65: GL tag expansion.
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
  -- chapter_226_line_64: GL tag disintegration.
  have row_64 : (gl_fXY f Y N) := by
    exact witness_row_65.2
  -- chapter_226_line_63: GL tag expansion.
  have row_63 : ((((gl_implication0 f Y) ∧ (gl_implication1 f N)) ∧ (gl_implication6 Y N f)) ∧ (gl_implication7 Y f)) := by
    simpa only [gl_fXY] using (row_64)
  -- chapter_226_line_62: GL tag disintegration.
  have row_62 : (gl_implication7 Y f) := by
    exact row_63.2
  -- chapter_226_line_61: GL tag expansion.
  have row_61 : (∀ («x̃» : α), ((Y «x̃») → (∀ («ỹ» : α), ((f «x̃» «ỹ») → (∀ («z̃» : α), ((f «x̃» «z̃») → («ỹ» = «z̃»))))))) := by
    simpa only [gl_implication7] using (row_62)
  -- chapter_226_line_60: GL tag disintegration.
  have row_60 : (gl_implication6 Y N f) := by
    exact row_63.1.2
  -- chapter_226_line_59: GL tag expansion.
  have row_59 : (∀ («x̃» : α), ((Y «x̃») → (gl_existence0 N «x̃» f))) := by
    simpa only [gl_implication6] using (row_60)
  -- chapter_226_line_58: GL tag disintegration.
  have row_58 : (gl_implication1 f N) := by
    exact row_63.1.1.2
  -- chapter_226_line_57: GL tag expansion.
  have row_57 : (∀ («x̃» : α) («ỹ» : α), ((f «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_58)
  -- chapter_226_line_56: GL tag disintegration.
  have row_56 : (gl_implication0 f Y) := by
    exact row_63.1.1.1
  -- chapter_226_line_55: GL tag expansion.
  have row_55 : (∀ («x̃» : α) («ỹ» : α), ((f «x̃» «ỹ») → (Y «x̃»))) := by
    simpa only [gl_implication0] using (row_56)
  -- chapter_226_line_54: GL tag disintegration.
  have row_54 : (gl_interval N add zero y Y) := by
    exact witness_row_65.1
  -- chapter_226_line_53: GL tag expansion.
  have row_53 : (((gl_implication74 g N add x) ∧ (gl_implication75 g f)) ∧ (gl_implication76 N add x f g)) := by
    simpa only [gl_limitSequence] using (row_68)
  -- chapter_226_line_52: GL tag disintegration.
  have row_52 : (gl_implication76 N add x f g) := by
    exact row_53.2
  -- chapter_226_line_51: GL tag expansion.
  have row_51 : (∀ («ñ» : α), ((gl_preorder N add «ñ» x) → (∀ («ỹ» : α), ((f «ñ» «ỹ») → (g «ñ» «ỹ»))))) := by
    simpa only [gl_implication76] using (row_52)
  -- chapter_226_line_50: GL tag disintegration.
  have row_50 : (gl_implication74 g N add x) := by
    exact row_53.1.1
  -- chapter_226_line_49: GL tag expansion.
  have row_49 : (∀ («x̃» : α) («ỹ» : α), ((g «x̃» «ỹ») → (gl_preorder N add «x̃» x))) := by
    simpa only [gl_implication74] using (row_50)
  -- chapter_226_line_48: GL tag disintegration.
  have row_48 : (gl_implication75 g f) := by
    exact row_53.1.2
  -- chapter_226_line_47: GL tag expansion.
  have row_47 : (∀ («x̃» : α) («ỹ» : α), ((g «x̃» «ỹ») → (f «x̃» «ỹ»))) := by
    simpa only [gl_implication75] using (row_48)
  -- chapter_226_line_46: GL tag implication composition.
  have row_46 : (∀ («x̃» : α) («ỹ» : α), ((g «x̃» «ỹ») → (N «ỹ»))) := by
    have composition_source_1 := row_47
    have composition_source_2 := row_57
    intro composition_argument_1
    intro composition_argument_2
    intro composition_premise_0
    exact composition_source_2 composition_argument_1 composition_argument_2 (composition_source_1 composition_argument_1 composition_argument_2 composition_premise_0)
  -- chapter_226_line_45: GL tag implication.
  have row_45 : (gl_existence7 N add Y x zero) := by
    apply row_66
    exact row_69
    exact row_54
  -- chapter_226_line_44: GL tag expansion.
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
  -- chapter_226_line_43: GL tag disintegration.
  have row_43 : (gl_limitSet N add Y x X) := by
    exact witness_row_44.1
  -- chapter_226_line_42: GL tag expansion.
  have row_42 : (((gl_subset X Y) ∧ (gl_implication42 X N add x)) ∧ (gl_implication79 Y N add x X)) := by
    simpa only [gl_limitSet] using (row_43)
  -- chapter_226_line_41: GL tag disintegration.
  have row_41 : (gl_implication42 X N add x) := by
    exact row_42.1.2
  -- chapter_226_line_40: GL tag expansion.
  have row_40 : (∀ («ñ» : α), ((X «ñ») → (gl_preorder N add «ñ» x))) := by
    simpa only [gl_implication42] using (row_41)
  -- chapter_226_line_39: GL tag disintegration.
  have row_39 : (gl_subset X Y) := by
    exact row_42.1.1
  -- chapter_226_line_38: GL tag expansion.
  have row_38 : (∀ («x̃» : α), ((X «x̃») → (Y «x̃»))) := by
    simpa only [gl_subset] using (row_39)
  -- chapter_226_line_37: GL tag disintegration.
  have row_37 : (gl_implication79 Y N add x X) := by
    exact row_42.2
  -- chapter_226_line_36: GL tag expansion.
  have row_36 : (∀ («ñ» : α), ((Y «ñ») → ((gl_preorder N add «ñ» x) → (X «ñ»)))) := by
    simpa only [gl_implication79] using (row_37)
  -- chapter_226_line_35: GL tag disintegration.
  have row_35 : (gl_interval N add zero x X) := by
    exact witness_row_44.2
  -- chapter_226_line_34: GL tag expansion for integration.
  have row_34 : ((gl_implication0 g X) ↔ (∀ (z : α) (y₂ : α), ((g z y₂) → (X z)))) := by
    exact Iff.rfl
  -- chapter_226_line_33: GL tag premise element.
  have row_33 : (∀ (z : α) (y₂ : α), ((g z y₂) → (g z y₂))) := by
    intro z
    intro y₂
    intro scope_premise_1
    exact scope_premise_1
  -- chapter_226_line_32: GL tag implication.
  have row_32 : (∀ (z : α) (y₂ : α), ((g z y₂) → (f z y₂))) := by
    intro z
    intro y₂
    intro scope_premise_1
    have scoped_fact_2 := row_33 z y₂ scope_premise_1
    apply row_47
    exact scoped_fact_2
  -- chapter_226_line_31: GL tag implication.
  have row_31 : (∀ (z : α) (y₂ : α), ((g z y₂) → (Y z))) := by
    intro z
    intro y₂
    intro scope_premise_1
    have scoped_fact_2 := row_32 z y₂ scope_premise_1
    apply row_55
    exact scoped_fact_2
  -- chapter_226_line_30: GL tag implication.
  have row_30 : (∀ (z : α) (y₂ : α), ((g z y₂) → (gl_preorder N add z x))) := by
    intro z
    intro y₂
    intro scope_premise_1
    have scoped_fact_2 := row_33 z y₂ scope_premise_1
    apply row_49
    exact scoped_fact_2
  -- chapter_226_line_29: GL tag implication.
  have row_29 : (∀ (z : α) (y₂ : α), ((g z y₂) → (X z))) := by
    intro z
    intro y₂
    intro scope_premise_1
    have scoped_fact_2 := row_31 z y₂ scope_premise_1
    have scoped_fact_3 := row_30 z y₂ scope_premise_1
    apply row_36
    exact scoped_fact_2
    exact scoped_fact_3
  -- chapter_226_line_28: GL tag expansion for integration.
  have row_28 : ((gl_implication6 X N g) ↔ (∀ (x₁ : α), ((X x₁) → (gl_existence0 N x₁ g)))) := by
    exact Iff.rfl
  -- chapter_226_line_27: GL tag premise element.
  have row_27 : (∀ (x₁ : α), ((X x₁) → (X x₁))) := by
    intro x₁
    intro scope_premise_1
    exact scope_premise_1
  -- chapter_226_line_26: GL tag implication.
  have row_26 : (∀ (x₁ : α), ((X x₁) → (Y x₁))) := by
    intro x₁
    intro scope_premise_1
    have scoped_fact_2 := row_27 x₁ scope_premise_1
    apply row_38
    exact scoped_fact_2
  -- chapter_226_line_25: GL tag implication.
  have row_25 : (∀ (x₁ : α), ((X x₁) → (gl_existence0 N x₁ f))) := by
    intro x₁
    intro scope_premise_1
    have scoped_fact_2 := row_26 x₁ scope_premise_1
    apply row_59
    exact scoped_fact_2
  -- chapter_226_line_24: GL tag expansion.
  have row_24 : (∀ (x₁ : α), ((X x₁) → (¬ (∀ (t₁ : α), ((N t₁) → (¬ (f x₁ t₁))))))) := by
    simpa only [gl_existence0] using (row_25)
  -- chapter_226_line_23: GL tag disintegration.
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
  -- chapter_226_line_22: GL tag disintegration.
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
  -- chapter_226_line_21: GL tag implication.
  have row_21 : (∀ (x₁ : α), ((X x₁) → (gl_preorder N add x₁ x))) := by
    intro x₁
    intro scope_premise_1
    have scoped_fact_2 := row_27 x₁ scope_premise_1
    apply row_40
    exact scoped_fact_2
  -- chapter_226_line_20: GL tag implication.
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
  -- chapter_226_line_19: GL tag expansion for integration.
  have row_19 : (∀ (x₁ : α), ((gl_existence0 N x₁ g) ↔ (¬ (∀ (u₁ : α), ((N u₁) → (¬ (g x₁ u₁))))))) := by
    intro x₁
    exact Iff.rfl
  -- chapter_226_line_18_rule: GL tag reformulation for integration >[bound].
  have row_18_rule : (∀ (x₁ : α), ((X x₁) → (∀ (cr18_1 : α), ((N cr18_1) → ((g x₁ cr18_1) → (gl_existence0 N x₁ g)))))) := by
    intro x₁
    intro scope_premise_1
    intro cr18_1
    intro integration_premise_1
    intro integration_premise_2
    apply (row_19 x₁).2
    intro universal_counterexample
    exact universal_counterexample cr18_1 integration_premise_1 integration_premise_2
  -- chapter_226_line_18: GL tag reformulation for integration >[bound].
  have row_18 : (∀ (x₁ : α), ((X x₁) → (gl_implication4 N x₁ g))) := by
    simpa only [gl_implication4] using row_18_rule
  -- chapter_226_line_17: GL tag expansion.
  have row_17 : (∀ (x₁ : α), ((X x₁) → (∀ (z₁ : α), ((N z₁) → ((g x₁ z₁) → (gl_existence0 N x₁ g)))))) := by
    simpa only [gl_implication4] using (row_18)
  -- chapter_226_line_16: GL tag implication.
  have row_16 : (∀ (x₁ : α), ((X x₁) → (gl_existence0 N x₁ g))) := by
    intro x₁
    intro scope_premise_1
    obtain ⟨t₁, witness_guard_1⟩ := row_22 x₁ scope_premise_1
    have scoped_fact_1 := row_17 x₁ scope_premise_1
    have scoped_fact_3 := row_20 x₁ scope_premise_1 t₁ witness_guard_1
    apply scoped_fact_1
    exact witness_guard_1.1
    exact scoped_fact_3
  -- chapter_226_line_15: GL tag expansion for integration.
  have row_15 : ((gl_implication7 X g) ↔ (∀ (y₁ : α), ((X y₁) → (∀ (t : α), ((g y₁ t) → (∀ (u : α), ((g y₁ u) → (t = u)))))))) := by
    exact Iff.rfl
  -- chapter_226_line_14: GL tag premise element.
  have row_14 : (∀ (y₁ : α), ((X y₁) → (∀ (t : α), ((g y₁ t) → (∀ (u : α), ((g y₁ u) → (X y₁))))))) := by
    intro y₁
    intro scope_premise_1
    intro t
    intro scope_premise_2
    intro u
    intro scope_premise_3
    exact scope_premise_1
  -- chapter_226_line_13: GL tag implication.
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
  -- chapter_226_line_12: GL tag premise element.
  have row_12 : (∀ (y₁ : α), ((X y₁) → (∀ (t : α), ((g y₁ t) → (∀ (u : α), ((g y₁ u) → (g y₁ u))))))) := by
    intro y₁
    intro scope_premise_1
    intro t
    intro scope_premise_2
    intro u
    intro scope_premise_3
    exact scope_premise_3
  -- chapter_226_line_11: GL tag implication.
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
  -- chapter_226_line_10: GL tag premise element.
  have row_10 : (∀ (y₁ : α), ((X y₁) → (∀ (t : α), ((g y₁ t) → (∀ (u : α), ((g y₁ u) → (g y₁ t))))))) := by
    intro y₁
    intro scope_premise_1
    intro t
    intro scope_premise_2
    intro u
    intro scope_premise_3
    exact scope_premise_2
  -- chapter_226_line_9: GL tag implication.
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
  -- chapter_226_line_8: GL tag implication.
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
  -- chapter_226_line_7: GL tag compilation.
  have row_7 : (gl_implication1 g N) := by
    simpa only [gl_implication1] using (row_46)
  -- chapter_226_line_6_rule: GL tag reformulation for integration flattened.
  have row_6_rule : (∀ (cr6_1 : GLSet α), ((gl_interval N add zero x cr6_1) → ((gl_implication0 g cr6_1) → ((gl_implication1 g N) → ((gl_implication6 cr6_1 N g) → ((gl_implication7 cr6_1 g) → (gl_sequence N add zero x g))))))) := by
    intro cr6_1
    intro integration_premise_1
    intro integration_premise_2
    intro integration_premise_3
    intro integration_premise_4
    intro integration_premise_5
    exact (fun flat_counterexample_1 => flat_counterexample_1 cr6_1 (integration_premise_1) (⟨⟨⟨integration_premise_2, integration_premise_3⟩, integration_premise_4⟩, integration_premise_5⟩))
  -- chapter_226_line_6: GL tag reformulation for integration flattened.
  have row_6 : (gl_implication49 N add zero x g) := by
    simpa only [gl_implication49] using row_6_rule
  -- chapter_226_line_5: GL tag expansion.
  have row_5 : (∀ (M : GLSet α), ((gl_interval N add zero x M) → ((gl_implication0 g M) → ((gl_implication1 g N) → ((gl_implication6 M N g) → ((gl_implication7 M g) → (gl_sequence N add zero x g))))))) := by
    simpa only [gl_implication49] using (row_6)
  -- chapter_226_line_4: GL tag validity name.
  have row_4 : (gl_implication6 X N g) := by
    simpa only [gl_implication6] using (row_16)
  -- chapter_226_line_3: GL tag validity name.
  have row_3 : (gl_implication7 X g) := by
    simpa only [gl_implication7] using (row_8)
  -- chapter_226_line_2: GL tag validity name.
  have row_2 : (gl_implication0 g X) := by
    simpa only [gl_implication0] using (row_29)
  -- chapter_226_line_1: GL tag implication.
  have row_1 : (gl_sequence N add zero x g) := by
    apply row_5
    exact row_35
    exact row_2
    exact row_7
    exact row_4
    exact row_3
  exact row_1

private theorem gauss_source_131_induction_typing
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
  -- chapter_243_line_10: GL tag task formulation.
  have row_10 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_243_line_9: GL tag expansion.
  have row_9 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_10)
  -- chapter_243_line_8: GL tag disintegration.
  have row_8 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_9.1.1.1
  -- chapter_243_line_7: GL tag expansion.
  have row_7 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_8)
  -- chapter_243_line_6: GL tag disintegration.
  have row_6 : (gl_fXY succ N N) := by
    exact row_7.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_243_line_5: GL tag expansion.
  have row_5 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_6)
  -- chapter_243_line_4: GL tag disintegration.
  have row_4 : (gl_implication0 succ N) := by
    exact row_5.1.1.1
  -- chapter_243_line_3: GL tag expansion.
  have row_3 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_4)
  -- chapter_243_line_2: GL tag task formulation.
  have row_2 : (succ x y) := by
    exact assumption_2
  -- chapter_243_line_1: GL tag implication.
  have row_1 : (N x) := by
    apply row_3
    exact row_2
  exact row_1

private theorem gauss_source_131_check_zero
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
    (assumption_62 : (succ x y))
    (assumption_61 : (gl_limitSequence N add x f g))
    (assumption_60 : (gl_sequence N add zero y g))
    (assumption_59 : (x = zero))
    : (gl_sequence N add zero x f) := by
  -- chapter_244_line_88: GL tag task formulation.
  have row_88 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_244_line_87: GL tag expansion.
  have row_87 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_88)
  -- chapter_244_line_86: GL tag disintegration.
  have row_86 : (succ zero one) := by
    exact row_87.1.1.2
  -- chapter_244_line_85: GL tag disintegration.
  have row_85 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_87.1.1.1
  -- chapter_244_line_84: GL tag expansion.
  have row_84 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_85)
  -- chapter_244_line_83: GL tag disintegration.
  have row_83 : (gl_implication21 N zero add) := by
    exact row_84.1.1.1.1.1.1.1.1.2
  -- chapter_244_line_82: GL tag expansion.
  have row_82 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_83)
  -- chapter_244_line_81: GL tag disintegration.
  have row_81 : (N zero) := by
    exact row_84.1.1.1.1.1.1.1.1.1.1.1.1.1
  -- chapter_244_line_80: GL tag disintegration.
  have row_80 : (gl_fXYZ add N N N) := by
    exact row_84.1.1.1.1.1.1.1.1.1.2
  -- chapter_244_line_79: GL tag expansion.
  have row_79 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_80)
  -- chapter_244_line_78: GL tag disintegration.
  have row_78 : (gl_implication13 add N) := by
    exact row_79.1.1.2
  -- chapter_244_line_77: GL tag expansion.
  have row_77 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_78)
  -- chapter_244_line_76: GL tag disintegration.
  have row_76 : (gl_implication12 add N) := by
    exact row_79.1.1.1.2
  -- chapter_244_line_75: GL tag expansion.
  have row_75 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_76)
  -- chapter_244_line_74: GL tag disintegration.
  have row_74 : (gl_implication11 add N) := by
    exact row_79.1.1.1.1
  -- chapter_244_line_73: GL tag expansion.
  have row_73 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_74)
  -- chapter_244_line_72: GL tag disintegration.
  have row_72 : (gl_implication18 N N N add) := by
    exact row_79.1.2
  -- chapter_244_line_71: GL tag expansion.
  have row_71 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_72)
  -- chapter_244_line_70: GL tag disintegration.
  have row_70 : (gl_implication23 N succ add) := by
    exact row_84.1.1.1.1.1.1.2
  -- chapter_244_line_69: GL tag expansion.
  have row_69 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («d̃» : α), ((add «ã» «ỹ» «d̃») → (succ «c̃» «d̃»))))))))) := by
    simpa only [gl_implication23] using (row_70)
  -- chapter_244_line_68: GL tag disintegration.
  have row_68 : (gl_fXY succ N N) := by
    exact row_84.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_244_line_67: GL tag expansion.
  have row_67 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_68)
  -- chapter_244_line_66: GL tag disintegration.
  have row_66 : (gl_implication7 N succ) := by
    exact row_67.2
  -- chapter_244_line_65: GL tag expansion.
  have row_65 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («z̃» : α), ((succ «x̃» «z̃») → («ỹ» = «z̃»))))))) := by
    simpa only [gl_implication7] using (row_66)
  -- chapter_244_line_64: GL tag disintegration.
  have row_64 : (gl_implication9 N zero succ) := by
    exact row_84.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_244_line_63: GL tag expansion.
  have row_63 : (∀ («x̃» : α), ((N «x̃») → (¬ (succ «x̃» zero)))) := by
    simpa only [gl_implication9] using (row_64)
  -- chapter_244_line_62: GL tag task formulation.
  have row_62 : (succ x y) := by
    exact assumption_62
  -- chapter_244_line_61: GL tag task formulation.
  have row_61 : (gl_limitSequence N add x f g) := by
    exact assumption_61
  -- chapter_244_line_60: GL tag task formulation.
  have row_60 : (gl_sequence N add zero y g) := by
    exact assumption_60
  -- chapter_244_line_59: GL tag recursion.
  have row_59 : (x = zero) := by
    exact assumption_59
  -- chapter_244_line_58: GL tag expansion.
  have row_58 : (((gl_implication74 g N add x) ∧ (gl_implication75 g f)) ∧ (gl_implication76 N add x f g)) := by
    simpa only [gl_limitSequence] using (row_61)
  -- chapter_244_line_57: GL tag disintegration.
  have row_57 : (gl_implication74 g N add x) := by
    exact row_58.1.1
  -- chapter_244_line_56: GL tag equality1.
  have row_56 : (gl_implication74 g N add zero) := by
    have equality_source := row_57
    have equality_step_1 := row_59
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_244_line_55: GL tag expansion.
  have row_55 : (¬ (∀ (X : GLSet α), ((gl_interval N add zero y X) → (¬ (gl_fXY g X N))))) := by
    simpa only [gl_sequence] using (row_60)
  have exists_row_55 : ∃ (X : GLSet α), ((gl_interval N add zero y X) ∧ (gl_fXY g X N)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_55
      intro X counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨X, counterexample_premise_0, counterexample_head⟩
  obtain ⟨X, witness_row_55⟩ := exists_row_55
  -- chapter_244_line_54: GL tag disintegration.
  have row_54 : (gl_interval N add zero y X) := by
    exact witness_row_55.1
  -- chapter_244_line_53: GL tag disintegration.
  have row_53 : (gl_fXY g X N) := by
    exact witness_row_55.2
  -- chapter_244_line_52: GL tag expansion.
  have row_52 : ((((gl_implication0 g X) ∧ (gl_implication1 g N)) ∧ (gl_implication6 X N g)) ∧ (gl_implication7 X g)) := by
    simpa only [gl_fXY] using (row_53)
  -- chapter_244_line_51: GL tag disintegration.
  have row_51 : (gl_implication6 X N g) := by
    exact row_52.1.2
  -- chapter_244_line_50: GL tag expansion.
  have row_50 : (∀ («x̃» : α), ((X «x̃») → (gl_existence0 N «x̃» g))) := by
    simpa only [gl_implication6] using (row_51)
  -- chapter_244_line_49: GL tag expansion.
  have row_49 : (((((gl_implication41 X N add zero) ∧ (gl_implication42 X N add y)) ∧ (gl_implication43 N add zero y X)) ∧ (N zero)) ∧ (N y)) := by
    simpa only [gl_interval] using (row_54)
  -- chapter_244_line_48: GL tag disintegration.
  have row_48 : (N y) := by
    exact row_49.2
  -- chapter_244_line_47: GL tag theorem.
  have row_47 := gauss_source_115 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_244_line_46: GL tag implication.
  have row_46 : (gl_existence7 N add X x zero) := by
    apply row_47
    exact row_62
    exact row_54
  -- chapter_244_line_45: GL tag expansion.
  have row_45 : (¬ (∀ (Y : GLSet α), ((gl_limitSet N add X x Y) → (¬ (gl_interval N add zero x Y))))) := by
    simpa only [gl_existence7] using (row_46)
  have exists_row_45 : ∃ (Y : GLSet α), ((gl_limitSet N add X x Y) ∧ (gl_interval N add zero x Y)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_45
      intro Y counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨Y, counterexample_premise_0, counterexample_head⟩
  obtain ⟨Y, witness_row_45⟩ := exists_row_45
  -- chapter_244_line_44: GL tag disintegration.
  have row_44 : (gl_interval N add zero x Y) := by
    exact witness_row_45.2
  -- chapter_244_line_43: GL tag expansion.
  have row_43 : (((((gl_implication41 Y N add zero) ∧ (gl_implication42 Y N add x)) ∧ (gl_implication43 N add zero x Y)) ∧ (N zero)) ∧ (N x)) := by
    simpa only [gl_interval] using (row_44)
  -- chapter_244_line_42: GL tag disintegration.
  have row_42 : (N x) := by
    exact row_43.2
  -- chapter_244_line_41: GL tag implication.
  have row_41 : (gl_existence1 N x zero add) := by
    apply row_71
    exact row_42
    exact row_81
  -- chapter_244_line_40: GL tag expansion for integration.
  have row_40 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_244_line_39_rule: GL tag reformulation for integration and.
  have row_39_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_244_line_39: GL tag reformulation for integration and.
  have row_39 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_39_rule
  -- chapter_244_line_38: GL tag expansion.
  have row_38 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_39)
  -- chapter_244_line_37: GL tag implication.
  have row_37 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_38
    exact row_85
    exact row_86
  have rule_row_36 := peano_source_044 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_244_line_36: GL tag implication.
  have row_36 : (add x one y) := by
    apply rule_row_36
    exact row_62
  -- chapter_244_line_35: GL tag implication grouping.
  have row_35 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (gl_and21 «ã» N «b̃» N «c̃» N))) := by
    have auxiliary_source_1 := row_73
    have auxiliary_source_2 := row_75
    have auxiliary_source_3 := row_77
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_argument_3
    intro auxiliary_premise
    exact ⟨⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩, (auxiliary_source_3 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩
  -- chapter_244_line_34: GL tag expansion for integration.
  have row_34 : ((gl_preorder N add x y) ↔ (¬ (∀ (c : α), ((N c) → (¬ (add x c y)))))) := by
    exact Iff.rfl
  -- chapter_244_line_33_rule: GL tag reformulation for integration >[bound].
  have row_33_rule : (∀ (cr33_1 : α), ((N cr33_1) → ((add x cr33_1 y) → (gl_preorder N add x y)))) := by
    intro cr33_1
    intro integration_premise_1
    intro integration_premise_2
    apply (row_34).2
    intro universal_counterexample
    exact universal_counterexample cr33_1 integration_premise_1 integration_premise_2
  -- chapter_244_line_33: GL tag reformulation for integration >[bound].
  have row_33 : (gl_implication39 N x y add) := by
    simpa only [gl_implication39] using row_33_rule
  -- chapter_244_line_32: GL tag expansion.
  have row_32 : (∀ (b : α), ((N b) → ((add x b y) → (gl_preorder N add x y)))) := by
    simpa only [gl_implication39] using (row_33)
  -- chapter_244_line_31: GL tag implication.
  have row_31 : (gl_and21 x N one N y N) := by
    apply row_35
    exact row_36
  -- chapter_244_line_30: GL tag expansion.
  have row_30 : (((N x) ∧ (N one)) ∧ (N y)) := by
    simpa only [gl_and21] using (row_31)
  -- chapter_244_line_29: GL tag disintegration.
  have row_29 : (N one) := by
    exact row_30.1.2
  -- chapter_244_line_28: GL tag implication.
  have row_28 : (gl_preorder N add x y) := by
    apply row_32
    exact row_29
    exact row_36
  -- chapter_244_line_27: GL tag expansion.
  have row_27 : (¬ (∀ (t : α), ((N t) → (¬ (add x zero t))))) := by
    simpa only [gl_existence1] using (row_41)
  have exists_row_27 : ∃ (t : α), ((N t) ∧ (add x zero t)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_27
      intro t counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨t, counterexample_premise_0, counterexample_head⟩
  obtain ⟨t, witness_row_27⟩ := exists_row_27
  -- chapter_244_line_26: GL tag disintegration.
  have row_26 : (add x zero t) := by
    exact witness_row_27.2
  -- chapter_244_line_25: GL tag disintegration.
  have row_25 : (N t) := by
    exact witness_row_27.1
  -- chapter_244_line_24: GL tag implication.
  have row_24 : (succ t y) := by
    apply row_69
    exact row_81
    exact row_86
    exact row_26
    exact row_36
  -- chapter_244_line_23: GL tag implication.
  have row_23 : (x = t) := by
    apply row_82
    exact row_42
    exact row_26
  -- chapter_244_line_22: GL tag symmetry of equality.
  have row_22 : (zero = x) := by
    exact Eq.symm row_59
  -- chapter_244_line_21: GL tag equality2.
  have row_21 : (zero = t) := by
    exact Eq.trans row_22 row_23
  -- chapter_244_line_20: GL tag equality1.
  have row_20 : (succ t one) := by
    have equality_source := row_86
    have equality_step_1 := row_21
    revert equality_source
    revert equality_step_1
    generalize zero = equality_name_1
    generalize t = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_244_line_19: GL tag implication.
  have row_19 : (y = one) := by
    apply row_65
    exact row_25
    exact row_24
    exact row_20
  -- chapter_244_line_18: GL tag theorem.
  have row_18 := gauss_source_121 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_244_line_17: GL tag implication.
  have row_17 : (X y) := by
    apply row_18
    exact row_54
  -- chapter_244_line_16: GL tag implication.
  have row_16 : (gl_existence0 N y g) := by
    apply row_50
    exact row_17
  -- chapter_244_line_15: GL tag equality1.
  have row_15 : (gl_existence0 N one g) := by
    have equality_source := row_16
    have equality_step_1 := row_19
    revert equality_source
    revert equality_step_1
    generalize y = equality_name_1
    generalize one = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_244_line_14: GL tag expansion.
  have row_14 : (¬ (∀ (z : α), ((N z) → (¬ (g one z))))) := by
    simpa only [gl_existence0] using (row_15)
  have exists_row_14 : ∃ (z : α), ((N z) ∧ (g one z)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_14
      intro z counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨z, counterexample_premise_0, counterexample_head⟩
  obtain ⟨z, witness_row_14⟩ := exists_row_14
  -- chapter_244_line_13: GL tag disintegration.
  have row_13 : (g one z) := by
    exact witness_row_14.2
  -- chapter_244_line_12: GL tag expansion.
  have row_12 : (∀ («x̃» : α) («ỹ» : α), ((g «x̃» «ỹ») → (gl_preorder N add «x̃» zero))) := by
    simpa only [gl_implication74] using (row_56)
  -- chapter_244_line_11: GL tag implication.
  have row_11 : (gl_preorder N add one zero) := by
    apply row_12
    exact row_13
  -- chapter_244_line_10: GL tag symmetry of equality.
  have row_10 : (one = y) := by
    exact Eq.symm row_19
  -- chapter_244_line_9: GL tag equality1.
  have row_9 : (gl_preorder N add y x) := by
    have equality_source := row_11
    have equality_step_1 := row_22
    have equality_step_2 := row_10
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
  have rule_row_8 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_244_line_8: GL tag implication.
  have row_8 : (x = y) := by
    apply rule_row_8
    exact row_28
    exact row_9
  -- chapter_244_line_7: GL tag equality2.
  have row_7 : (zero = y) := by
    exact Eq.trans row_22 row_8
  have rule_row_6 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_244_line_6: GL tag implication.
  have row_6 : (y = x) := by
    apply rule_row_6
    exact row_9
    exact row_28
  -- chapter_244_line_5: GL tag equality2.
  have row_5 : (y = zero) := by
    exact Eq.trans row_6 row_59
  -- chapter_244_line_4: GL tag equality2.
  have row_4 : (one = zero) := by
    exact Eq.trans row_10 row_5
  -- chapter_244_line_3: GL tag equality1.
  have row_3 : (succ y zero) := by
    have equality_source := row_86
    have equality_step_1 := row_7
    have equality_step_2 := row_4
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
  -- chapter_244_line_2: GL tag implication.
  have row_2 : (¬ (succ y zero)) := by
    apply row_63
    exact row_48
  -- chapter_244_line_1: GL tag vacuous truth.
  have row_1 : (gl_sequence N add zero x f) := by
    exact False.elim (row_2 row_3)
  exact row_1

private theorem gauss_source_131_check_induction_condition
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
    (assumption_58 : (succ x y))
    (assumption_57 : (gl_limitSequence N add x f g))
    (assumption_56 : (gl_sequence N add zero y g))
    (assumption_55 : (succ previous x))
    : (gl_sequence N add zero x f) := by
  -- chapter_245_line_76: GL tag task formulation.
  have row_76 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_245_line_75: GL tag expansion.
  have row_75 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_76)
  -- chapter_245_line_74: GL tag disintegration.
  have row_74 : (succ zero one) := by
    exact row_75.1.1.2
  -- chapter_245_line_73: GL tag disintegration.
  have row_73 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_75.1.1.1
  -- chapter_245_line_72: GL tag expansion.
  have row_72 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_73)
  -- chapter_245_line_71: GL tag disintegration.
  have row_71 : (gl_fXY succ N N) := by
    exact row_72.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_245_line_70: GL tag expansion.
  have row_70 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_71)
  -- chapter_245_line_69: GL tag disintegration.
  have row_69 : (gl_implication0 succ N) := by
    exact row_70.1.1.1
  -- chapter_245_line_68: GL tag expansion.
  have row_68 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_69)
  -- chapter_245_line_67: GL tag disintegration.
  have row_67 : (gl_implication1 succ N) := by
    exact row_70.1.1.2
  -- chapter_245_line_66: GL tag expansion.
  have row_66 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_67)
  -- chapter_245_line_65: GL tag disintegration.
  have row_65 : (N zero) := by
    exact row_72.1.1.1.1.1.1.1.1.1.1.1.1.1
  -- chapter_245_line_64: GL tag disintegration.
  have row_64 : (gl_fXYZ add N N N) := by
    exact row_72.1.1.1.1.1.1.1.1.1.2
  -- chapter_245_line_63: GL tag expansion.
  have row_63 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_64)
  -- chapter_245_line_62: GL tag disintegration.
  have row_62 : (gl_implication18 N N N add) := by
    exact row_63.1.2
  -- chapter_245_line_61: GL tag expansion.
  have row_61 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_62)
  -- chapter_245_line_60: GL tag disintegration.
  have row_60 : (gl_implication21 N zero add) := by
    exact row_72.1.1.1.1.1.1.1.1.2
  -- chapter_245_line_59: GL tag expansion.
  have row_59 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_60)
  -- chapter_245_line_58: GL tag task formulation.
  have row_58 : (succ x y) := by
    exact assumption_58
  -- chapter_245_line_57: GL tag task formulation.
  have row_57 : (gl_limitSequence N add x f g) := by
    exact assumption_57
  -- chapter_245_line_56: GL tag task formulation.
  have row_56 : (gl_sequence N add zero y g) := by
    exact assumption_56
  -- chapter_245_line_55: GL tag recursion.
  have row_55 : (succ previous x) := by
    exact assumption_55
  -- chapter_245_line_54: GL tag implication.
  have row_54 : (N x) := by
    apply row_66
    exact row_55
  -- chapter_245_line_53: GL tag implication.
  have row_53 : (gl_existence1 N x zero add) := by
    apply row_61
    exact row_54
    exact row_65
  -- chapter_245_line_52: GL tag expansion.
  have row_52 : (¬ (∀ (m : α), ((N m) → (¬ (add x zero m))))) := by
    simpa only [gl_existence1] using (row_53)
  have exists_row_52 : ∃ (m : α), ((N m) ∧ (add x zero m)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_52
      intro m counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨m, counterexample_premise_0, counterexample_head⟩
  obtain ⟨m, witness_row_52⟩ := exists_row_52
  -- chapter_245_line_51: GL tag disintegration.
  have row_51 : (add x zero m) := by
    exact witness_row_52.2
  -- chapter_245_line_50: GL tag implication.
  have row_50 : (x = m) := by
    apply row_59
    exact row_54
    exact row_51
  -- chapter_245_line_49: GL tag expansion.
  have row_49 : (((gl_implication74 g N add x) ∧ (gl_implication75 g f)) ∧ (gl_implication76 N add x f g)) := by
    simpa only [gl_limitSequence] using (row_57)
  -- chapter_245_line_48: GL tag disintegration.
  have row_48 : (gl_implication74 g N add x) := by
    exact row_49.1.1
  -- chapter_245_line_47: GL tag expansion.
  have row_47 : (∀ («x̃» : α) («ỹ» : α), ((g «x̃» «ỹ») → (gl_preorder N add «x̃» x))) := by
    simpa only [gl_implication74] using (row_48)
  -- chapter_245_line_46: GL tag expansion.
  have row_46 : (¬ (∀ (L : GLSet α), ((gl_interval N add zero y L) → (¬ (gl_fXY g L N))))) := by
    simpa only [gl_sequence] using (row_56)
  have exists_row_46 : ∃ (L : GLSet α), ((gl_interval N add zero y L) ∧ (gl_fXY g L N)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_46
      intro L counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨L, counterexample_premise_0, counterexample_head⟩
  obtain ⟨L, witness_row_46⟩ := exists_row_46
  -- chapter_245_line_45: GL tag disintegration.
  have row_45 : (gl_fXY g L N) := by
    exact witness_row_46.2
  -- chapter_245_line_44: GL tag expansion.
  have row_44 : ((((gl_implication0 g L) ∧ (gl_implication1 g N)) ∧ (gl_implication6 L N g)) ∧ (gl_implication7 L g)) := by
    simpa only [gl_fXY] using (row_45)
  -- chapter_245_line_43: GL tag disintegration.
  have row_43 : (gl_implication6 L N g) := by
    exact row_44.1.2
  -- chapter_245_line_42: GL tag expansion.
  have row_42 : (∀ («x̃» : α), ((L «x̃») → (gl_existence0 N «x̃» g))) := by
    simpa only [gl_implication6] using (row_43)
  -- chapter_245_line_41: GL tag disintegration.
  have row_41 : (gl_interval N add zero y L) := by
    exact witness_row_46.1
  -- chapter_245_line_40: GL tag theorem.
  have row_40 := gauss_source_121 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_245_line_39: GL tag implication.
  have row_39 : (L y) := by
    apply row_40
    exact row_41
  -- chapter_245_line_38: GL tag implication.
  have row_38 : (gl_existence0 N y g) := by
    apply row_42
    exact row_39
  -- chapter_245_line_37: GL tag expansion.
  have row_37 : (¬ (∀ (z : α), ((N z) → (¬ (g y z))))) := by
    simpa only [gl_existence0] using (row_38)
  have exists_row_37 : ∃ (z : α), ((N z) ∧ (g y z)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_37
      intro z counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨z, counterexample_premise_0, counterexample_head⟩
  obtain ⟨z, witness_row_37⟩ := exists_row_37
  -- chapter_245_line_36: GL tag disintegration.
  have row_36 : (g y z) := by
    exact witness_row_37.2
  -- chapter_245_line_35: GL tag implication.
  have row_35 : (gl_preorder N add y x) := by
    apply row_47
    exact row_36
  -- chapter_245_line_34: GL tag expansion for integration.
  have row_34 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_245_line_33_rule: GL tag reformulation for integration and.
  have row_33_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_245_line_33: GL tag reformulation for integration and.
  have row_33 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_33_rule
  -- chapter_245_line_32: GL tag expansion.
  have row_32 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_33)
  -- chapter_245_line_31: GL tag implication.
  have row_31 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_32
    exact row_73
    exact row_74
  -- chapter_245_line_30: GL tag implication grouping.
  have row_30 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (gl_and20 «x̃» N «ỹ» N))) := by
    have auxiliary_source_1 := row_68
    have auxiliary_source_2 := row_66
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_premise
    exact ⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise)⟩
  -- chapter_245_line_29: GL tag implication.
  have row_29 : (gl_and20 zero N one N) := by
    apply row_30
    exact row_74
  -- chapter_245_line_28: GL tag expansion.
  have row_28 : ((N zero) ∧ (N one)) := by
    simpa only [gl_and20] using (row_29)
  -- chapter_245_line_27: GL tag disintegration.
  have row_27 : (N one) := by
    exact row_28.2
  -- chapter_245_line_26: GL tag expansion for integration.
  have row_26 : ((gl_preorder N add x y) ↔ (¬ (∀ (c : α), ((N c) → (¬ (add x c y)))))) := by
    exact Iff.rfl
  -- chapter_245_line_25_rule: GL tag reformulation for integration >[bound].
  have row_25_rule : (∀ (cr25_1 : α), ((N cr25_1) → ((add x cr25_1 y) → (gl_preorder N add x y)))) := by
    intro cr25_1
    intro integration_premise_1
    intro integration_premise_2
    apply (row_26).2
    intro universal_counterexample
    exact universal_counterexample cr25_1 integration_premise_1 integration_premise_2
  -- chapter_245_line_25: GL tag reformulation for integration >[bound].
  have row_25 : (gl_implication39 N x y add) := by
    simpa only [gl_implication39] using row_25_rule
  -- chapter_245_line_24: GL tag expansion.
  have row_24 : (∀ (b : α), ((N b) → ((add x b y) → (gl_preorder N add x y)))) := by
    simpa only [gl_implication39] using (row_25)
  have rule_row_23 := peano_source_044 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_245_line_23: GL tag implication.
  have row_23 : (add x one y) := by
    apply rule_row_23
    exact row_58
  -- chapter_245_line_22: GL tag implication.
  have row_22 : (gl_preorder N add x y) := by
    apply row_24
    exact row_27
    exact row_23
  have rule_row_21 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_245_line_21: GL tag implication.
  have row_21 : (x = y) := by
    apply rule_row_21
    exact row_22
    exact row_35
  have rule_row_20 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_245_line_20: GL tag implication.
  have row_20 : (y = x) := by
    apply rule_row_20
    exact row_35
    exact row_22
  -- chapter_245_line_19: GL tag equality1.
  have row_19 : (gl_interval N add zero x L) := by
    have equality_source := row_41
    have equality_step_1 := row_20
    revert equality_source
    revert equality_step_1
    generalize y = equality_name_1
    generalize x = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_245_line_18: GL tag equality1.
  have row_18 : (gl_preorder N add m y) := by
    have equality_source := row_22
    have equality_step_1 := row_50
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize m = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_245_line_17: GL tag equality1.
  have row_17 : (gl_preorder N add y m) := by
    have equality_source := row_35
    have equality_step_1 := row_50
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize m = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  have rule_row_16 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_245_line_16: GL tag implication.
  have row_16 : (m = y) := by
    apply rule_row_16
    exact row_18
    exact row_17
  have rule_row_15 := peano_source_094 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_245_line_15: GL tag implication.
  have row_15 : (y = m) := by
    apply rule_row_15
    exact row_17
    exact row_18
  -- chapter_245_line_14: GL tag equality1.
  have row_14 : (succ x m) := by
    have equality_source := row_58
    have equality_step_1 := row_15
    revert equality_source
    revert equality_step_1
    generalize y = equality_name_1
    generalize m = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_245_line_13: GL tag equality1.
  have row_13 : (succ m y) := by
    have equality_source := row_58
    have equality_step_1 := row_50
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize m = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_245_line_12: GL tag theorem.
  have row_12 := gauss_source_115 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_245_line_11: GL tag implication.
  have row_11 : (gl_existence7 N add L m zero) := by
    apply row_12
    exact row_13
    exact row_41
  -- chapter_245_line_10: GL tag symmetry of equality.
  have row_10 : (m = x) := by
    exact Eq.symm row_50
  -- chapter_245_line_9: GL tag equality1.
  have row_9 : (gl_existence7 N add L x zero) := by
    have equality_source := row_11
    have equality_step_1 := row_10
    revert equality_source
    revert equality_step_1
    generalize m = equality_name_1
    generalize x = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_245_line_8: GL tag expansion.
  have row_8 : (¬ (∀ (M : GLSet α), ((gl_limitSet N add L x M) → (¬ (gl_interval N add zero x M))))) := by
    simpa only [gl_existence7] using (row_9)
  have exists_row_8 : ∃ (M : GLSet α), ((gl_limitSet N add L x M) ∧ (gl_interval N add zero x M)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_8
      intro M counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨M, counterexample_premise_0, counterexample_head⟩
  obtain ⟨M, witness_row_8⟩ := exists_row_8
  -- chapter_245_line_7: GL tag disintegration.
  have row_7 : (gl_limitSet N add L x M) := by
    exact witness_row_8.1
  -- chapter_245_line_6: GL tag disintegration.
  have row_6 : (gl_interval N add zero x M) := by
    exact witness_row_8.2
  -- chapter_245_line_5: GL tag theorem.
  have row_5 := gauss_source_128 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_245_line_4: GL tag implication.
  have row_4 : (¬ (gl_interval N add zero m M)) := by
    apply row_5
    exact row_14
    exact row_7
    exact row_19
  -- chapter_245_line_3: GL tag equality1.
  have row_3 : (¬ (gl_interval N add zero y M)) := by
    have equality_source := row_4
    have equality_step_1 := row_16
    revert equality_source
    revert equality_step_1
    generalize m = equality_name_1
    generalize y = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_245_line_2: GL tag equality1.
  have row_2 : (gl_interval N add zero y M) := by
    have equality_source := row_6
    have equality_step_1 := row_21
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize y = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_245_line_1: GL tag vacuous truth.
  have row_1 : (gl_sequence N add zero x f) := by
    exact False.elim (row_3 row_2)
  exact row_1

theorem gauss_source_131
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
    have typingRule := gauss_source_131_induction_typing N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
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
    have zeroRule := gauss_source_131_check_zero N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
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
    have stepRule := gauss_source_131_check_induction_condition N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
    exact stepRule f g induction_n induction_m y step_premise_1 step_premise_2 step_premise_3 step_induction_assumption_1
  have inductionProperty : (∀ (y : α), ((succ x y) → (∀ (f : GLBinaryRelation α) (g : GLBinaryRelation α), ((gl_limitSequence N add x f g) → ((gl_sequence N add zero y g) → (gl_sequence N add zero x f)))))) := by
    exact relationalInduction
      (fun induction_value => (∀ (y : α), ((succ induction_value y) → (∀ (f : GLBinaryRelation α) (g : GLBinaryRelation α), ((gl_limitSequence N add induction_value f g) → ((gl_sequence N add zero y g) → (gl_sequence N add zero induction_value f)))))))
      x
      inductionBase
      inductionStep
      inductionMember
  exact inductionProperty y premise_1 f g premise_2 premise_3

theorem gauss_source_133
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
  have reformulationSource := gauss_source_132 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  have defined_output_totality : (∀ (M : GLSet α) (y : α), (gl_limitSet N add M y (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 y)))) := by
    simp only [gl_limitSet, gl_subset, gl_implication42, gl_implication79]
    intro M y
    exact ⟨⟨(fun x_1 definition_premise_0 => definition_premise_0.1), (fun x_1 definition_premise_0 => definition_premise_0.2)⟩, (fun x_1 definition_premise_0 definition_premise_1 => ⟨definition_premise_0, definition_premise_1⟩)⟩
  -- chapter_247_line_1: GL tag reformulated from.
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

theorem gauss_source_141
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
  have reformulationSource := gauss_source_140 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  have defined_output_totality : (∀ (M : GLSet α) (y : α), (gl_limitSet N add M y (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 y)))) := by
    simp only [gl_limitSet, gl_subset, gl_implication42, gl_implication79]
    intro M y
    exact ⟨⟨(fun x_1 definition_premise_0 => definition_premise_0.1), (fun x_1 definition_premise_0 => definition_premise_0.2)⟩, (fun x_1 definition_premise_0 definition_premise_1 => ⟨definition_premise_0, definition_premise_1⟩)⟩
  -- chapter_255_line_1: GL tag reformulated from.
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

theorem gauss_source_144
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
    : (∀ (x : α) (y : α), ((succ x y) → (∀ (f : GLBinaryRelation α) (g : GLBinaryRelation α), ((gl_limitSequence N add one f g) → ((gl_sequence N add zero x f) → (¬ (gl_sequence N add zero y g))))))) := by
  intro x
  intro y
  intro premise_1
  intro f
  intro g
  intro premise_2
  intro premise_3
  intro reductio
  -- chapter_258_line_16: GL tag task formulation.
  have row_16 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_258_line_15: GL tag task formulation.
  have row_15 : (succ x y) := by
    exact premise_1
  -- chapter_258_line_14: GL tag task formulation.
  have row_14 : (gl_limitSequence N add one f g) := by
    exact premise_2
  -- chapter_258_line_13: GL tag task formulation.
  have row_13 : (gl_sequence N add zero x f) := by
    exact premise_3
  -- chapter_258_line_12: GL tag task formulation.
  have row_12 : (gl_sequence N add zero y g) := by
    exact reductio
  -- chapter_258_line_11: GL tag variable copy.
  have row_11 : (y = y) := by
    rfl
  -- chapter_258_line_10: GL tag equality1.
  have row_10 : (succ x y) := by
    have equality_source := row_15
    have equality_step_1 := row_11
    revert equality_source
    revert equality_step_1
    generalize y = equality_name_1
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_258_line_9: GL tag expansion.
  have row_9 : (¬ (∀ (X : GLSet α), ((gl_interval N add zero y X) → (¬ (gl_fXY g X N))))) := by
    simpa only [gl_sequence] using (row_12)
  have exists_row_9 : ∃ (X : GLSet α), ((gl_interval N add zero y X) ∧ (gl_fXY g X N)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_9
      intro X counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨X, counterexample_premise_0, counterexample_head⟩
  obtain ⟨X, witness_row_9⟩ := exists_row_9
  -- chapter_258_line_8: GL tag disintegration.
  have row_8 : (gl_interval N add zero y X) := by
    exact witness_row_9.1
  -- chapter_258_line_7: GL tag disintegration.
  have row_7 : (gl_fXY g X N) := by
    exact witness_row_9.2
  -- chapter_258_line_6: GL tag equality1.
  have row_6 : (gl_interval N add zero y X) := by
    have equality_source := row_8
    have equality_step_1 := row_11
    revert equality_source
    revert equality_step_1
    generalize y = equality_name_1
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_258_line_5: GL tag theorem.
  have row_5 := gauss_source_120 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_258_line_4: GL tag implication.
  have row_4 : (gl_sequence N add zero y g) := by
    apply row_5
    exact row_7
    exact row_6
  -- chapter_258_line_3: GL tag theorem.
  have row_3 := gauss_source_143 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_258_line_2: GL tag implication.
  have row_2 : (¬ (gl_sequence N add zero x f)) := by
    apply row_3
    exact row_10
    exact row_14
    exact row_4
  -- chapter_258_line_1: GL tag contradiction.
  have row_1 : (¬ (gl_sequence N add zero y g)) := by
    exact False.elim (row_2 row_13)
  exact row_1 reductio

theorem gauss_source_147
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
    : (∀ (x : α) (y : α), ((succ x y) → (∀ (f : GLBinaryRelation α) (g : GLBinaryRelation α), ((gl_limitSequence N add two f g) → ((gl_sequence N add zero x f) → (¬ (gl_sequence N add zero y g))))))) := by
  intro x
  intro y
  intro premise_1
  intro f
  intro g
  intro premise_2
  intro premise_3
  intro reductio
  -- chapter_261_line_16: GL tag task formulation.
  have row_16 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_261_line_15: GL tag task formulation.
  have row_15 : (succ x y) := by
    exact premise_1
  -- chapter_261_line_14: GL tag task formulation.
  have row_14 : (gl_limitSequence N add two f g) := by
    exact premise_2
  -- chapter_261_line_13: GL tag task formulation.
  have row_13 : (gl_sequence N add zero x f) := by
    exact premise_3
  -- chapter_261_line_12: GL tag task formulation.
  have row_12 : (gl_sequence N add zero y g) := by
    exact reductio
  -- chapter_261_line_11: GL tag variable copy.
  have row_11 : (y = y) := by
    rfl
  -- chapter_261_line_10: GL tag equality1.
  have row_10 : (succ x y) := by
    have equality_source := row_15
    have equality_step_1 := row_11
    revert equality_source
    revert equality_step_1
    generalize y = equality_name_1
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_261_line_9: GL tag expansion.
  have row_9 : (¬ (∀ (X : GLSet α), ((gl_interval N add zero y X) → (¬ (gl_fXY g X N))))) := by
    simpa only [gl_sequence] using (row_12)
  have exists_row_9 : ∃ (X : GLSet α), ((gl_interval N add zero y X) ∧ (gl_fXY g X N)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_9
      intro X counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨X, counterexample_premise_0, counterexample_head⟩
  obtain ⟨X, witness_row_9⟩ := exists_row_9
  -- chapter_261_line_8: GL tag disintegration.
  have row_8 : (gl_interval N add zero y X) := by
    exact witness_row_9.1
  -- chapter_261_line_7: GL tag disintegration.
  have row_7 : (gl_fXY g X N) := by
    exact witness_row_9.2
  -- chapter_261_line_6: GL tag equality1.
  have row_6 : (gl_interval N add zero y X) := by
    have equality_source := row_8
    have equality_step_1 := row_11
    revert equality_source
    revert equality_step_1
    generalize y = equality_name_1
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_261_line_5: GL tag theorem.
  have row_5 := gauss_source_120 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_261_line_4: GL tag implication.
  have row_4 : (gl_sequence N add zero y g) := by
    apply row_5
    exact row_7
    exact row_6
  -- chapter_261_line_3: GL tag theorem.
  have row_3 := gauss_source_146 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_261_line_2: GL tag implication.
  have row_2 : (¬ (gl_sequence N add zero x f)) := by
    apply row_3
    exact row_10
    exact row_14
    exact row_4
  -- chapter_261_line_1: GL tag contradiction.
  have row_1 : (¬ (gl_sequence N add zero y g)) := by
    exact False.elim (row_2 row_13)
  exact row_1 reductio

theorem gauss_source_117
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
  have reformulationSource := gauss_source_116 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  have defined_output_totality : (∀ (x : α) (f : GLBinaryRelation α), (gl_limitSequence N add x f (fun (x_1 : α) (x_2 : α) => (gl_preorder N add x_1 x) ∧ (f x_1 x_2)))) := by
    simp only [gl_limitSequence, gl_implication74, gl_implication75, gl_implication76]
    intro x f
    exact ⟨⟨(fun x_1 x_2 definition_premise_0 => definition_premise_0.1), (fun x_1 x_2 definition_premise_0 => definition_premise_0.2)⟩, (fun x_1 definition_premise_0 x_2 definition_premise_1 => ⟨definition_premise_0, definition_premise_1⟩)⟩
  -- chapter_227_line_1: GL tag reformulated from.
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

theorem gauss_source_145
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
    : (∀ (x : α) (y : α), ((succ x y) → (∀ (f : GLBinaryRelation α), ((gl_sequence N add zero x f) → (gl_existence12 N add one f zero y))))) := by
  have reformulationSource := gauss_source_144 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  have defined_output_totality : (∀ (f : GLBinaryRelation α), (gl_limitSequence N add one f (fun (x_1 : α) (x_2 : α) => (gl_preorder N add x_1 one) ∧ (f x_1 x_2)))) := by
    simp only [gl_limitSequence, gl_implication74, gl_implication75, gl_implication76]
    intro f
    exact ⟨⟨(fun x_1 x_2 definition_premise_0 => definition_premise_0.1), (fun x_1 x_2 definition_premise_0 => definition_premise_0.2)⟩, (fun x_1 definition_premise_0 x_2 definition_premise_1 => ⟨definition_premise_0, definition_premise_1⟩)⟩
  -- chapter_259_line_1: GL tag reformulated from.
  have row_1 : (∀ (x : α) (y : α), ((succ x y) → (∀ (f : GLBinaryRelation α), ((gl_sequence N add zero x f) → (gl_existence12 N add one f zero y))))) := by
    classical
    intro x
    intro y
    intro reformulation_premise_1
    intro f
    intro reformulation_premise_2
    simp only [gl_existence12]
    intro no_defined_output
    have defined_output : (gl_limitSequence N add one f (fun (x_1 : α) (x_2 : α) => (gl_preorder N add x_1 one) ∧ (f x_1 x_2))) := defined_output_totality f
    have output_result : (¬ (gl_sequence N add zero y (fun (x_1 : α) (x_2 : α) => (gl_preorder N add x_1 one) ∧ (f x_1 x_2)))) := by
      exact reformulationSource _ _ reformulation_premise_1 _ (fun (x_1 : α) (x_2 : α) => (gl_preorder N add x_1 one) ∧ (f x_1 x_2)) defined_output reformulation_premise_2
    exact no_defined_output (fun (x_1 : α) (x_2 : α) => (gl_preorder N add x_1 one) ∧ (f x_1 x_2)) defined_output output_result
  exact row_1

theorem gauss_source_148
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
    : (∀ (x : α) (y : α), ((succ x y) → (∀ (f : GLBinaryRelation α), ((gl_sequence N add zero x f) → (gl_existence12 N add two f zero y))))) := by
  have reformulationSource := gauss_source_147 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  have defined_output_totality : (∀ (f : GLBinaryRelation α), (gl_limitSequence N add two f (fun (x_1 : α) (x_2 : α) => (gl_preorder N add x_1 two) ∧ (f x_1 x_2)))) := by
    simp only [gl_limitSequence, gl_implication74, gl_implication75, gl_implication76]
    intro f
    exact ⟨⟨(fun x_1 x_2 definition_premise_0 => definition_premise_0.1), (fun x_1 x_2 definition_premise_0 => definition_premise_0.2)⟩, (fun x_1 definition_premise_0 x_2 definition_premise_1 => ⟨definition_premise_0, definition_premise_1⟩)⟩
  -- chapter_262_line_1: GL tag reformulated from.
  have row_1 : (∀ (x : α) (y : α), ((succ x y) → (∀ (f : GLBinaryRelation α), ((gl_sequence N add zero x f) → (gl_existence12 N add two f zero y))))) := by
    classical
    intro x
    intro y
    intro reformulation_premise_1
    intro f
    intro reformulation_premise_2
    simp only [gl_existence12]
    intro no_defined_output
    have defined_output : (gl_limitSequence N add two f (fun (x_1 : α) (x_2 : α) => (gl_preorder N add x_1 two) ∧ (f x_1 x_2))) := defined_output_totality f
    have output_result : (¬ (gl_sequence N add zero y (fun (x_1 : α) (x_2 : α) => (gl_preorder N add x_1 two) ∧ (f x_1 x_2)))) := by
      exact reformulationSource _ _ reformulation_premise_1 _ (fun (x_1 : α) (x_2 : α) => (gl_preorder N add x_1 two) ∧ (f x_1 x_2)) defined_output reformulation_premise_2
    exact no_defined_output (fun (x_1 : α) (x_2 : α) => (gl_preorder N add x_1 two) ∧ (f x_1 x_2)) defined_output output_result
  exact row_1

private theorem gauss_source_125_induction_typing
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
  -- chapter_235_line_5: GL tag task formulation.
  have row_5 : (gl_fold N succ add add identity zero m p) := by
    exact assumption_5
  -- chapter_235_line_4: GL tag expansion.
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
  -- chapter_235_line_3: GL tag disintegration.
  have row_3 : (gl_interval N add zero m X) := by
    exact witness_row_4.1
  -- chapter_235_line_2: GL tag expansion.
  have row_2 : (((((gl_implication41 X N add zero) ∧ (gl_implication42 X N add m)) ∧ (gl_implication43 N add zero m X)) ∧ (N zero)) ∧ (N m)) := by
    simpa only [gl_interval] using (row_3)
  -- chapter_235_line_1: GL tag disintegration.
  have row_1 : (N m) := by
    exact row_2.2
  exact row_1

private theorem gauss_source_125_check_zero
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
  -- chapter_236_line_72: GL tag task formulation.
  have row_72 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_236_line_71: GL tag expansion.
  have row_71 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_72)
  -- chapter_236_line_70: GL tag disintegration.
  have row_70 : (gl_identity N identity) := by
    exact row_71.2
  -- chapter_236_line_69: GL tag expansion.
  have row_69 : (((gl_implication0 identity N) ∧ (gl_implication30 identity)) ∧ (gl_implication31 N identity)) := by
    simpa only [gl_identity] using (row_70)
  -- chapter_236_line_68: GL tag disintegration.
  have row_68 : (gl_implication31 N identity) := by
    exact row_69.2
  -- chapter_236_line_67: GL tag expansion.
  have row_67 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((«x̃» = «ỹ») → (identity «x̃» «ỹ»))))) := by
    simpa only [gl_implication31] using (row_68)
  -- chapter_236_line_66: GL tag disintegration.
  have row_66 : (succ zero one) := by
    exact row_71.1.1.2
  -- chapter_236_line_65: GL tag disintegration.
  have row_65 : (succ one two) := by
    exact row_71.1.2
  -- chapter_236_line_64: GL tag disintegration.
  have row_64 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_71.1.1.1
  -- chapter_236_line_63: GL tag expansion.
  have row_63 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_64)
  -- chapter_236_line_62: GL tag disintegration.
  have row_62 : (N zero) := by
    exact row_63.1.1.1.1.1.1.1.1.1.1.1.1.1
  -- chapter_236_line_61: GL tag disintegration.
  have row_61 : (gl_fXYZ add N N N) := by
    exact row_63.1.1.1.1.1.1.1.1.1.2
  -- chapter_236_line_60: GL tag expansion.
  have row_60 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_61)
  -- chapter_236_line_59: GL tag disintegration.
  have row_59 : (gl_implication18 N N N add) := by
    exact row_60.1.2
  -- chapter_236_line_58: GL tag expansion.
  have row_58 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_59)
  -- chapter_236_line_57: GL tag disintegration.
  have row_57 : (gl_implication21 N zero add) := by
    exact row_63.1.1.1.1.1.1.1.1.2
  -- chapter_236_line_56: GL tag expansion.
  have row_56 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_57)
  -- chapter_236_line_55: GL tag disintegration.
  have row_55 : (gl_fXY succ N N) := by
    exact row_63.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_236_line_54: GL tag expansion.
  have row_54 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_55)
  -- chapter_236_line_53: GL tag disintegration.
  have row_53 : (gl_implication1 succ N) := by
    exact row_54.1.1.2
  -- chapter_236_line_52: GL tag expansion.
  have row_52 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_53)
  -- chapter_236_line_51: GL tag disintegration.
  have row_51 : (gl_implication0 succ N) := by
    exact row_54.1.1.1
  -- chapter_236_line_50: GL tag expansion.
  have row_50 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_51)
  -- chapter_236_line_49: GL tag disintegration.
  have row_49 : (gl_implication26 zero N mul) := by
    exact row_63.1.1.2
  -- chapter_236_line_48: GL tag expansion.
  have row_48 : (∀ («c̃» : α), ((«c̃» = zero) → (∀ («ã» : α), ((N «ã») → ((N «c̃») → (mul «ã» zero «c̃»)))))) := by
    simpa only [gl_implication26] using (row_49)
  -- chapter_236_line_47: GL tag task formulation.
  have row_47 : (mul m y c) := by
    exact assumption_47
  -- chapter_236_line_46: GL tag task formulation.
  have row_46 : (gl_fold N succ add add identity zero m p) := by
    exact assumption_46
  -- chapter_236_line_45: GL tag recursion.
  have row_45 : (m = zero) := by
    exact assumption_45
  -- chapter_236_line_44: GL tag equality1.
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
  -- chapter_236_line_43: GL tag implication grouping.
  have row_43 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (gl_and20 «x̃» N «ỹ» N))) := by
    have auxiliary_source_1 := row_50
    have auxiliary_source_2 := row_52
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_premise
    exact ⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise)⟩
  -- chapter_236_line_42: GL tag implication.
  have row_42 : (gl_and20 one N two N) := by
    apply row_43
    exact row_65
  -- chapter_236_line_41: GL tag expansion.
  have row_41 : ((N one) ∧ (N two)) := by
    simpa only [gl_and20] using (row_42)
  -- chapter_236_line_40: GL tag disintegration.
  have row_40 : (N two) := by
    exact row_41.2
  -- chapter_236_line_39: GL tag expansion.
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
  -- chapter_236_line_38: GL tag disintegration.
  have row_38 : (gl_interval N add zero m X) := by
    exact witness_row_39.1
  -- chapter_236_line_37: GL tag expansion.
  have row_37 : (((((gl_implication41 X N add zero) ∧ (gl_implication42 X N add m)) ∧ (gl_implication43 N add zero m X)) ∧ (N zero)) ∧ (N m)) := by
    simpa only [gl_interval] using (row_38)
  -- chapter_236_line_36: GL tag disintegration.
  have row_36 : (N m) := by
    exact row_37.2
  -- chapter_236_line_35: GL tag disintegration.
  have row_35 : (gl_existence2 X N zero identity m p succ add) := by
    exact witness_row_39.2
  -- chapter_236_line_34: GL tag expansion.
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
  -- chapter_236_line_33: GL tag disintegration.
  have row_33 : (gl_and0 zero identity f m p X succ add) := by
    exact witness_row_34.2
  -- chapter_236_line_32: GL tag expansion.
  have row_32 : (((gl_implication58 zero identity f) ∧ (f m p)) ∧ (gl_implication59 X succ f identity add)) := by
    simpa only [gl_and0] using (row_33)
  -- chapter_236_line_31: GL tag disintegration.
  have row_31 : (gl_implication58 zero identity f) := by
    exact row_32.1.1
  -- chapter_236_line_30: GL tag expansion.
  have row_30 : (∀ («ỹ» : α), ((identity zero «ỹ») → (f zero «ỹ»))) := by
    simpa only [gl_implication58] using (row_31)
  -- chapter_236_line_29: GL tag disintegration.
  have row_29 : (f m p) := by
    exact row_32.1.2
  -- chapter_236_line_28: GL tag disintegration.
  have row_28 : (gl_fXY f X N) := by
    exact witness_row_34.1
  -- chapter_236_line_27: GL tag expansion.
  have row_27 : ((((gl_implication0 f X) ∧ (gl_implication1 f N)) ∧ (gl_implication6 X N f)) ∧ (gl_implication7 X f)) := by
    simpa only [gl_fXY] using (row_28)
  -- chapter_236_line_26: GL tag disintegration.
  have row_26 : (gl_implication0 f X) := by
    exact row_27.1.1.1
  -- chapter_236_line_25: GL tag expansion.
  have row_25 : (∀ («x̃» : α) («ỹ» : α), ((f «x̃» «ỹ») → (X «x̃»))) := by
    simpa only [gl_implication0] using (row_26)
  -- chapter_236_line_24: GL tag disintegration.
  have row_24 : (gl_implication7 X f) := by
    exact row_27.2
  -- chapter_236_line_23: GL tag expansion.
  have row_23 : (∀ («x̃» : α), ((X «x̃») → (∀ («ỹ» : α), ((f «x̃» «ỹ») → (∀ («z̃» : α), ((f «x̃» «z̃») → («ỹ» = «z̃»))))))) := by
    simpa only [gl_implication7] using (row_24)
  -- chapter_236_line_22: GL tag implication.
  have row_22 : (mul two zero m) := by
    apply row_48
    exact row_45
    exact row_40
    exact row_36
  -- chapter_236_line_21: GL tag equality1.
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
  -- chapter_236_line_20: GL tag implication.
  have row_20 : (gl_existence1 N m zero add) := by
    apply row_58
    exact row_36
    exact row_62
  -- chapter_236_line_19: GL tag expansion.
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
  -- chapter_236_line_18: GL tag disintegration.
  have row_18 : (add m zero z) := by
    exact witness_row_19.2
  -- chapter_236_line_17: GL tag implication.
  have row_17 : (m = z) := by
    apply row_56
    exact row_36
    exact row_18
  -- chapter_236_line_16: GL tag implication.
  have row_16 : (identity m z) := by
    apply row_67
    exact row_36
    exact row_17
  -- chapter_236_line_15: GL tag symmetry of equality.
  have row_15 : (z = m) := by
    exact Eq.symm row_17
  -- chapter_236_line_14: GL tag equality1.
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
  -- chapter_236_line_13: GL tag implication.
  have row_13 : (f zero m) := by
    apply row_30
    exact row_14
  -- chapter_236_line_12: GL tag equality1.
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
  -- chapter_236_line_11: GL tag implication.
  have row_11 : (X m) := by
    apply row_25
    exact row_29
  -- chapter_236_line_10: GL tag expansion for integration.
  have row_10 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_236_line_9_rule: GL tag reformulation for integration and.
  have row_9_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_236_line_9: GL tag reformulation for integration and.
  have row_9 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_9_rule
  -- chapter_236_line_8: GL tag expansion.
  have row_8 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_9)
  -- chapter_236_line_7: GL tag implication.
  have row_7 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_8
    exact row_64
    exact row_66
  have rule_row_6 := peano_source_052 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_236_line_6: GL tag implication.
  have row_6 : (zero = c) := by
    apply rule_row_6
    exact row_44
  -- chapter_236_line_5: GL tag symmetry of equality.
  have row_5 : (zero = m) := by
    exact Eq.symm row_45
  -- chapter_236_line_4: GL tag equality1.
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
  -- chapter_236_line_3: GL tag implication.
  have row_3 : (c = p) := by
    apply row_23
    exact row_11
    exact row_4
    exact row_29
  -- chapter_236_line_2: GL tag equality2.
  have row_2 : (zero = p) := by
    exact Eq.trans row_6 row_3
  -- chapter_236_line_1: GL tag equality1.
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

private theorem gauss_source_125_check_induction_condition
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
    (assumption_158 : (mul m y c))
    (assumption_157 : (gl_fold N succ add add identity zero m p))
    (assumption_156 : (succ m y))
    (assumption_155 : (succ previous m))
    (assumption_154 : (∀ («ỹ» : α) («c̃» : α), ((mul previous «ỹ» «c̃») → (∀ («p̃» : α), ((gl_fold N succ add add identity zero previous «p̃») → ((succ previous «ỹ») → (mul two «p̃» «c̃»)))))))
    : (mul two p c) := by
  -- chapter_237_line_187: GL tag task formulation.
  have row_187 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_237_line_186: GL tag expansion.
  have row_186 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_187)
  -- chapter_237_line_185: GL tag disintegration.
  have row_185 : (gl_identity N identity) := by
    exact row_186.2
  -- chapter_237_line_184: GL tag expansion.
  have row_184 : (((gl_implication0 identity N) ∧ (gl_implication30 identity)) ∧ (gl_implication31 N identity)) := by
    simpa only [gl_identity] using (row_185)
  -- chapter_237_line_183: GL tag disintegration.
  have row_183 : (gl_implication31 N identity) := by
    exact row_184.2
  -- chapter_237_line_182: GL tag expansion.
  have row_182 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((«x̃» = «ỹ») → (identity «x̃» «ỹ»))))) := by
    simpa only [gl_implication31] using (row_183)
  -- chapter_237_line_181: GL tag disintegration.
  have row_181 : (succ one two) := by
    exact row_186.1.2
  -- chapter_237_line_180: GL tag disintegration.
  have row_180 : (succ zero one) := by
    exact row_186.1.1.2
  -- chapter_237_line_179: GL tag disintegration.
  have row_179 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_186.1.1.1
  -- chapter_237_line_178: GL tag expansion.
  have row_178 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_179)
  -- chapter_237_line_177: GL tag disintegration.
  have row_177 : (gl_implication24 N succ add) := by
    exact row_178.1.1.1.1.1.2
  -- chapter_237_line_176: GL tag expansion.
  have row_176 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («z̃» : α), ((succ «c̃» «z̃») → (add «ã» «ỹ» «z̃»))))))))) := by
    simpa only [gl_implication24] using (row_177)
  -- chapter_237_line_175: GL tag disintegration.
  have row_175 : (N zero) := by
    exact row_178.1.1.1.1.1.1.1.1.1.1.1.1.1
  -- chapter_237_line_174: GL tag disintegration.
  have row_174 : (gl_fXYZ add N N N) := by
    exact row_178.1.1.1.1.1.1.1.1.1.2
  -- chapter_237_line_173: GL tag expansion.
  have row_173 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_174)
  -- chapter_237_line_172: GL tag disintegration.
  have row_172 : (gl_implication18 N N N add) := by
    exact row_173.1.2
  -- chapter_237_line_171: GL tag expansion.
  have row_171 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_172)
  -- chapter_237_line_170: GL tag disintegration.
  have row_170 : (gl_implication21 N zero add) := by
    exact row_178.1.1.1.1.1.1.1.1.2
  -- chapter_237_line_169: GL tag expansion.
  have row_169 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_170)
  -- chapter_237_line_168: GL tag disintegration.
  have row_168 : (gl_fXY succ N N) := by
    exact row_178.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_237_line_167: GL tag expansion.
  have row_167 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_168)
  -- chapter_237_line_166: GL tag disintegration.
  have row_166 : (gl_implication0 succ N) := by
    exact row_167.1.1.1
  -- chapter_237_line_165: GL tag expansion.
  have row_165 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_166)
  -- chapter_237_line_164: GL tag disintegration.
  have row_164 : (gl_implication1 succ N) := by
    exact row_167.1.1.2
  -- chapter_237_line_163: GL tag expansion.
  have row_163 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_164)
  -- chapter_237_line_162: GL tag disintegration.
  have row_162 : (gl_fXYZ mul N N N) := by
    exact row_178.1.1.1.1.2
  -- chapter_237_line_161: GL tag expansion.
  have row_161 : (((((gl_implication11 mul N) ∧ (gl_implication12 mul N)) ∧ (gl_implication13 mul N)) ∧ (gl_implication18 N N N mul)) ∧ (gl_implication19 N N mul)) := by
    simpa only [gl_fXYZ] using (row_162)
  -- chapter_237_line_160: GL tag disintegration.
  have row_160 : (gl_implication18 N N N mul) := by
    exact row_161.1.2
  -- chapter_237_line_159: GL tag expansion.
  have row_159 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» mul))))) := by
    simpa only [gl_implication18] using (row_160)
  -- chapter_237_line_158: GL tag task formulation.
  have row_158 : (mul m y c) := by
    exact assumption_158
  -- chapter_237_line_157: GL tag task formulation.
  have row_157 : (gl_fold N succ add add identity zero m p) := by
    exact assumption_157
  -- chapter_237_line_156: GL tag task formulation.
  have row_156 : (succ m y) := by
    exact assumption_156
  -- chapter_237_line_155: GL tag recursion.
  have row_155 : (succ previous m) := by
    exact assumption_155
  -- chapter_237_line_154: GL tag recursion.
  have row_154 : (∀ («ỹ» : α) («c̃» : α), ((mul previous «ỹ» «c̃») → (∀ («p̃» : α), ((gl_fold N succ add add identity zero previous «p̃») → ((succ previous «ỹ») → (mul two «p̃» «c̃»)))))) := by
    exact assumption_154
  -- chapter_237_line_153: GL tag expansion.
  have row_153 : (¬ (∀ (X : GLSet α), ((gl_interval N add zero m X) → (¬ (gl_existence2 X N zero identity m p succ add))))) := by
    simpa only [gl_fold] using (row_157)
  have exists_row_153 : ∃ (X : GLSet α), ((gl_interval N add zero m X) ∧ (gl_existence2 X N zero identity m p succ add)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_153
      intro X counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨X, counterexample_premise_0, counterexample_head⟩
  obtain ⟨X, witness_row_153⟩ := exists_row_153
  -- chapter_237_line_152: GL tag disintegration.
  have row_152 : (gl_existence2 X N zero identity m p succ add) := by
    exact witness_row_153.2
  -- chapter_237_line_151: GL tag expansion.
  have row_151 : (¬ (∀ (f : GLBinaryRelation α), ((gl_fXY f X N) → (¬ (gl_and0 zero identity f m p X succ add))))) := by
    simpa only [gl_existence2] using (row_152)
  have exists_row_151 : ∃ (f : GLBinaryRelation α), ((gl_fXY f X N) ∧ (gl_and0 zero identity f m p X succ add)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_151
      intro f counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨f, counterexample_premise_0, counterexample_head⟩
  obtain ⟨f, witness_row_151⟩ := exists_row_151
  -- chapter_237_line_150: GL tag disintegration.
  have row_150 : (gl_and0 zero identity f m p X succ add) := by
    exact witness_row_151.2
  -- chapter_237_line_149: GL tag expansion.
  have row_149 : (((gl_implication58 zero identity f) ∧ (f m p)) ∧ (gl_implication59 X succ f identity add)) := by
    simpa only [gl_and0] using (row_150)
  -- chapter_237_line_148: GL tag disintegration.
  have row_148 : (gl_implication58 zero identity f) := by
    exact row_149.1.1
  -- chapter_237_line_147: GL tag expansion.
  have row_147 : (∀ («ỹ» : α), ((identity zero «ỹ») → (f zero «ỹ»))) := by
    simpa only [gl_implication58] using (row_148)
  -- chapter_237_line_146: GL tag disintegration.
  have row_146 : (gl_implication59 X succ f identity add) := by
    exact row_149.2
  -- chapter_237_line_145: GL tag expansion.
  have row_145 : (∀ («x̃» : α), ((X «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → ((X «ỹ») → (∀ («z̃» : α), ((f «x̃» «z̃») → (∀ («t̃» : α), ((identity «ỹ» «t̃») → (∀ («c̃» : α), ((add «z̃» «t̃» «c̃») → (f «ỹ» «c̃»)))))))))))) := by
    simpa only [gl_implication59] using (row_146)
  -- chapter_237_line_144: GL tag disintegration.
  have row_144 : (f m p) := by
    exact row_149.1.2
  -- chapter_237_line_143: GL tag disintegration.
  have row_143 : (gl_fXY f X N) := by
    exact witness_row_151.1
  -- chapter_237_line_142: GL tag expansion.
  have row_142 : ((((gl_implication0 f X) ∧ (gl_implication1 f N)) ∧ (gl_implication6 X N f)) ∧ (gl_implication7 X f)) := by
    simpa only [gl_fXY] using (row_143)
  -- chapter_237_line_141: GL tag disintegration.
  have row_141 : (gl_implication0 f X) := by
    exact row_142.1.1.1
  -- chapter_237_line_140: GL tag expansion.
  have row_140 : (∀ («x̃» : α) («ỹ» : α), ((f «x̃» «ỹ») → (X «x̃»))) := by
    simpa only [gl_implication0] using (row_141)
  -- chapter_237_line_139: GL tag disintegration.
  have row_139 : (gl_interval N add zero m X) := by
    exact witness_row_153.1
  -- chapter_237_line_138: GL tag expansion.
  have row_138 : (((((gl_implication41 X N add zero) ∧ (gl_implication42 X N add m)) ∧ (gl_implication43 N add zero m X)) ∧ (N zero)) ∧ (N m)) := by
    simpa only [gl_interval] using (row_139)
  -- chapter_237_line_137: GL tag disintegration.
  have row_137 : (N m) := by
    exact row_138.2
  -- chapter_237_line_136: GL tag disintegration.
  have row_136 : (gl_implication7 X f) := by
    exact row_142.2
  -- chapter_237_line_135: GL tag expansion.
  have row_135 : (∀ («x̃» : α), ((X «x̃») → (∀ («ỹ» : α), ((f «x̃» «ỹ») → (∀ («z̃» : α), ((f «x̃» «z̃») → («ỹ» = «z̃»))))))) := by
    simpa only [gl_implication7] using (row_136)
  -- chapter_237_line_134: GL tag disintegration.
  have row_134 : (gl_implication6 X N f) := by
    exact row_142.1.2
  -- chapter_237_line_133: GL tag expansion.
  have row_133 : (∀ («x̃» : α), ((X «x̃») → (gl_existence0 N «x̃» f))) := by
    simpa only [gl_implication6] using (row_134)
  -- chapter_237_line_132: GL tag implication.
  have row_132 : (X m) := by
    apply row_140
    exact row_144
  -- chapter_237_line_131: GL tag theorem.
  have row_131 := gauss_source_115 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_237_line_130: GL tag implication.
  have row_130 : (gl_existence7 N add X previous zero) := by
    apply row_131
    exact row_155
    exact row_139
  -- chapter_237_line_129: GL tag implication.
  have row_129 : (gl_existence1 N m zero add) := by
    apply row_171
    exact row_137
    exact row_175
  -- chapter_237_line_128: GL tag expansion.
  have row_128 : (¬ (∀ (z : α), ((N z) → (¬ (add m zero z))))) := by
    simpa only [gl_existence1] using (row_129)
  have exists_row_128 : ∃ (z : α), ((N z) ∧ (add m zero z)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_128
      intro z counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨z, counterexample_premise_0, counterexample_head⟩
  obtain ⟨z, witness_row_128⟩ := exists_row_128
  -- chapter_237_line_127: GL tag disintegration.
  have row_127 : (add m zero z) := by
    exact witness_row_128.2
  -- chapter_237_line_126: GL tag implication.
  have row_126 : (m = z) := by
    apply row_169
    exact row_137
    exact row_127
  -- chapter_237_line_125: GL tag implication.
  have row_125 : (identity m z) := by
    apply row_182
    exact row_137
    exact row_126
  -- chapter_237_line_124: GL tag expansion.
  have row_124 : (¬ (∀ (M : GLSet α), ((gl_limitSet N add X previous M) → (¬ (gl_interval N add zero previous M))))) := by
    simpa only [gl_existence7] using (row_130)
  have exists_row_124 : ∃ (M : GLSet α), ((gl_limitSet N add X previous M) ∧ (gl_interval N add zero previous M)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_124
      intro M counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨M, counterexample_premise_0, counterexample_head⟩
  obtain ⟨M, witness_row_124⟩ := exists_row_124
  -- chapter_237_line_123: GL tag disintegration.
  have row_123 : (gl_interval N add zero previous M) := by
    exact witness_row_124.2
  -- chapter_237_line_122: GL tag expansion.
  have row_122 : (((((gl_implication41 M N add zero) ∧ (gl_implication42 M N add previous)) ∧ (gl_implication43 N add zero previous M)) ∧ (N zero)) ∧ (N previous)) := by
    simpa only [gl_interval] using (row_123)
  -- chapter_237_line_121: GL tag disintegration.
  have row_121 : (gl_implication41 M N add zero) := by
    exact row_122.1.1.1.1
  -- chapter_237_line_120: GL tag expansion.
  have row_120 : (∀ («m̃» : α), ((M «m̃») → (gl_preorder N add zero «m̃»))) := by
    simpa only [gl_implication41] using (row_121)
  -- chapter_237_line_119: GL tag disintegration.
  have row_119 : (gl_limitSet N add X previous M) := by
    exact witness_row_124.1
  -- chapter_237_line_118: GL tag expansion.
  have row_118 : (((gl_subset M X) ∧ (gl_implication42 M N add previous)) ∧ (gl_implication79 X N add previous M)) := by
    simpa only [gl_limitSet] using (row_119)
  -- chapter_237_line_117: GL tag disintegration.
  have row_117 : (gl_subset M X) := by
    exact row_118.1.1
  -- chapter_237_line_116: GL tag expansion.
  have row_116 : (∀ («x̃» : α), ((M «x̃») → (X «x̃»))) := by
    simpa only [gl_subset] using (row_117)
  -- chapter_237_line_115: GL tag disintegration.
  have row_115 : (gl_implication42 M N add previous) := by
    exact row_118.1.2
  -- chapter_237_line_114: GL tag expansion.
  have row_114 : (∀ («ñ» : α), ((M «ñ») → (gl_preorder N add «ñ» previous))) := by
    simpa only [gl_implication42] using (row_115)
  -- chapter_237_line_113: GL tag theorem.
  have row_113 := gauss_source_121 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_237_line_112: GL tag implication.
  have row_112 : (M previous) := by
    apply row_113
    exact row_123
  -- chapter_237_line_111: GL tag implication.
  have row_111 : (X previous) := by
    apply row_116
    exact row_112
  -- chapter_237_line_110: GL tag theorem.
  have row_110 := gauss_source_120 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_237_line_109: GL tag implication.
  have row_109 : (gl_sequence N add zero m f) := by
    apply row_110
    exact row_143
    exact row_139
  -- chapter_237_line_108: GL tag theorem.
  have row_108 := gauss_source_117 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_237_line_107: GL tag implication.
  have row_107 : (gl_existence11 N add previous f zero) := by
    apply row_108
    exact row_155
    exact row_109
  -- chapter_237_line_106: GL tag expansion.
  have row_106 : (¬ (∀ (g : GLBinaryRelation α), ((gl_limitSequence N add previous f g) → (¬ (gl_sequence N add zero previous g))))) := by
    simpa only [gl_existence11] using (row_107)
  have exists_row_106 : ∃ (g : GLBinaryRelation α), ((gl_limitSequence N add previous f g) ∧ (gl_sequence N add zero previous g)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_106
      intro g counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨g, counterexample_premise_0, counterexample_head⟩
  obtain ⟨g, witness_row_106⟩ := exists_row_106
  -- chapter_237_line_105: GL tag disintegration.
  have row_105 : (gl_limitSequence N add previous f g) := by
    exact witness_row_106.1
  -- chapter_237_line_104: GL tag expansion.
  have row_104 : (((gl_implication74 g N add previous) ∧ (gl_implication75 g f)) ∧ (gl_implication76 N add previous f g)) := by
    simpa only [gl_limitSequence] using (row_105)
  -- chapter_237_line_103: GL tag disintegration.
  have row_103 : (gl_sequence N add zero previous g) := by
    exact witness_row_106.2
  -- chapter_237_line_102: GL tag expansion.
  have row_102 : (¬ (∀ (Y : GLSet α), ((gl_interval N add zero previous Y) → (¬ (gl_fXY g Y N))))) := by
    simpa only [gl_sequence] using (row_103)
  have exists_row_102 : ∃ (Y : GLSet α), ((gl_interval N add zero previous Y) ∧ (gl_fXY g Y N)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_102
      intro Y counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨Y, counterexample_premise_0, counterexample_head⟩
  obtain ⟨Y, witness_row_102⟩ := exists_row_102
  -- chapter_237_line_101: GL tag disintegration.
  have row_101 : (gl_interval N add zero previous Y) := by
    exact witness_row_102.1
  -- chapter_237_line_100: GL tag disintegration.
  have row_100 : (gl_fXY g Y N) := by
    exact witness_row_102.2
  -- chapter_237_line_99: GL tag expansion.
  have row_99 : ((((gl_implication0 g Y) ∧ (gl_implication1 g N)) ∧ (gl_implication6 Y N g)) ∧ (gl_implication7 Y g)) := by
    simpa only [gl_fXY] using (row_100)
  -- chapter_237_line_98: GL tag disintegration.
  have row_98 : (gl_implication6 Y N g) := by
    exact row_99.1.2
  -- chapter_237_line_97: GL tag expansion.
  have row_97 : (∀ («x̃» : α), ((Y «x̃») → (gl_existence0 N «x̃» g))) := by
    simpa only [gl_implication6] using (row_98)
  -- chapter_237_line_96: GL tag disintegration.
  have row_96 : (gl_implication75 g f) := by
    exact row_104.1.2
  -- chapter_237_line_95: GL tag expansion.
  have row_95 : (∀ («x̃» : α) («ỹ» : α), ((g «x̃» «ỹ») → (f «x̃» «ỹ»))) := by
    simpa only [gl_implication75] using (row_96)
  -- chapter_237_line_94: GL tag disintegration.
  have row_94 : (gl_implication76 N add previous f g) := by
    exact row_104.2
  -- chapter_237_line_93: GL tag expansion.
  have row_93 : (∀ («ñ» : α), ((gl_preorder N add «ñ» previous) → (∀ («ỹ» : α), ((f «ñ» «ỹ») → (g «ñ» «ỹ»))))) := by
    simpa only [gl_implication76] using (row_94)
  -- chapter_237_line_92: GL tag disintegration.
  have row_92 : (gl_implication7 Y g) := by
    exact row_99.2
  -- chapter_237_line_91: GL tag expansion.
  have row_91 : (∀ («x̃» : α), ((Y «x̃») → (∀ («ỹ» : α), ((g «x̃» «ỹ») → (∀ («z̃» : α), ((g «x̃» «z̃») → («ỹ» = «z̃»))))))) := by
    simpa only [gl_implication7] using (row_92)
  -- chapter_237_line_90: GL tag theorem.
  have row_90 := gauss_source_119 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_237_line_89: GL tag implication.
  have row_89 : (gl_preorder N add zero previous) := by
    apply row_120
    exact row_112
  -- chapter_237_line_88: GL tag implication.
  have row_88 : (gl_fXY g M N) := by
    apply row_90
    exact row_123
    exact row_103
  -- chapter_237_line_87: GL tag implication.
  have row_87 : (Y previous) := by
    apply row_113
    exact row_101
  -- chapter_237_line_86: GL tag implication.
  have row_86 : (gl_existence0 N previous g) := by
    apply row_97
    exact row_87
  -- chapter_237_line_85: GL tag expansion.
  have row_85 : (¬ (∀ (b : α), ((N b) → (¬ (g previous b))))) := by
    simpa only [gl_existence0] using (row_86)
  have exists_row_85 : ∃ (b : α), ((N b) ∧ (g previous b)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_85
      intro b counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨b, counterexample_premise_0, counterexample_head⟩
  obtain ⟨b, witness_row_85⟩ := exists_row_85
  -- chapter_237_line_84: GL tag disintegration.
  have row_84 : (g previous b) := by
    exact witness_row_85.2
  -- chapter_237_line_83: GL tag disintegration.
  have row_83 : (N b) := by
    exact witness_row_85.1
  -- chapter_237_line_82: GL tag implication.
  have row_82 : (N previous) := by
    apply row_165
    exact row_155
  -- chapter_237_line_81: GL tag implication.
  have row_81 : (gl_existence1 N previous zero add) := by
    apply row_171
    exact row_82
    exact row_175
  -- chapter_237_line_80: GL tag expansion.
  have row_80 : (¬ (∀ (x₁ : α), ((N x₁) → (¬ (add previous zero x₁))))) := by
    simpa only [gl_existence1] using (row_81)
  have exists_row_80 : ∃ (x₁ : α), ((N x₁) ∧ (add previous zero x₁)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_80
      intro x₁ counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨x₁, counterexample_premise_0, counterexample_head⟩
  obtain ⟨x₁, witness_row_80⟩ := exists_row_80
  -- chapter_237_line_79: GL tag disintegration.
  have row_79 : (add previous zero x₁) := by
    exact witness_row_80.2
  -- chapter_237_line_78: GL tag implication.
  have row_78 : (previous = x₁) := by
    apply row_169
    exact row_82
    exact row_79
  -- chapter_237_line_77: GL tag equality1.
  have row_77 : (gl_interval N add zero x₁ M) := by
    have equality_source := row_123
    have equality_step_1 := row_78
    revert equality_source
    revert equality_step_1
    generalize previous = equality_name_1
    generalize x₁ = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_237_line_76: GL tag implication.
  have row_76 : (M x₁) := by
    apply row_113
    exact row_77
  -- chapter_237_line_75: GL tag implication.
  have row_75 : (gl_preorder N add x₁ previous) := by
    apply row_114
    exact row_76
  -- chapter_237_line_74: GL tag implication.
  have row_74 : (gl_existence0 N previous f) := by
    apply row_133
    exact row_111
  -- chapter_237_line_73: GL tag expansion.
  have row_73 : (¬ (∀ (u₁ : α), ((N u₁) → (¬ (f previous u₁))))) := by
    simpa only [gl_existence0] using (row_74)
  have exists_row_73 : ∃ (u₁ : α), ((N u₁) ∧ (f previous u₁)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_73
      intro u₁ counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨u₁, counterexample_premise_0, counterexample_head⟩
  obtain ⟨u₁, witness_row_73⟩ := exists_row_73
  -- chapter_237_line_72: GL tag disintegration.
  have row_72 : (f previous u₁) := by
    exact witness_row_73.2
  -- chapter_237_line_71: GL tag equality1.
  have row_71 : (f x₁ u₁) := by
    have equality_source := row_72
    have equality_step_1 := row_78
    revert equality_source
    revert equality_step_1
    generalize previous = equality_name_1
    generalize x₁ = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_237_line_70: GL tag implication.
  have row_70 : (g x₁ u₁) := by
    apply row_93
    exact row_75
    exact row_71
  -- chapter_237_line_69: GL tag symmetry of equality.
  have row_69 : (x₁ = previous) := by
    exact Eq.symm row_78
  -- chapter_237_line_68: GL tag equality1.
  have row_68 : (g previous u₁) := by
    have equality_source := row_70
    have equality_step_1 := row_69
    revert equality_source
    revert equality_step_1
    generalize x₁ = equality_name_1
    generalize previous = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_237_line_67: GL tag implication.
  have row_67 : (u₁ = b) := by
    apply row_91
    exact row_87
    exact row_68
    exact row_84
  -- chapter_237_line_66: GL tag expansion for integration.
  have row_66 : ((gl_and0 zero identity g previous u₁ M succ add) ↔ (((gl_implication58 zero identity g) ∧ (g previous u₁)) ∧ (gl_implication59 M succ g identity add))) := by
    exact Iff.rfl
  -- chapter_237_line_65_rule: GL tag reformulation for integration and.
  have row_65_rule : ((gl_implication58 zero identity g) → ((g previous u₁) → ((gl_implication59 M succ g identity add) → (gl_and0 zero identity g previous u₁ M succ add)))) := by
    intro integration_premise_1
    intro integration_premise_2
    intro integration_premise_3
    simp only [gl_and0]
    exact ⟨⟨integration_premise_1, integration_premise_2⟩, integration_premise_3⟩
  -- chapter_237_line_65: GL tag reformulation for integration and.
  have row_65 : (gl_implication60 zero identity g previous u₁ M succ add) := by
    simpa only [gl_implication60] using row_65_rule
  -- chapter_237_line_64: GL tag equality1.
  have row_64 : (gl_implication60 zero identity g previous b M succ add) := by
    have equality_source := row_65
    have equality_step_1 := row_67
    revert equality_source
    revert equality_step_1
    generalize u₁ = equality_name_1
    generalize b = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_237_line_63: GL tag expansion.
  have row_63 : ((gl_implication58 zero identity g) → ((g previous b) → ((gl_implication59 M succ g identity add) → (gl_and0 zero identity g previous b M succ add)))) := by
    simpa only [gl_implication60] using (row_64)
  -- chapter_237_line_62: GL tag expansion for integration.
  have row_62 : ((gl_existence2 M N zero identity previous u₁ succ add) ↔ (¬ (∀ (g : GLBinaryRelation α), ((gl_fXY g M N) → (¬ (gl_and0 zero identity g previous u₁ M succ add)))))) := by
    exact Iff.rfl
  -- chapter_237_line_61_rule: GL tag reformulation for integration >[].
  have row_61_rule : ((gl_fXY g M N) → ((gl_and0 zero identity g previous u₁ M succ add) → (gl_existence2 M N zero identity previous u₁ succ add))) := by
    intro integration_premise_1
    intro integration_premise_2
    apply (row_62).2
    intro universal_counterexample
    exact universal_counterexample g integration_premise_1 integration_premise_2
  -- chapter_237_line_61: GL tag reformulation for integration >[].
  have row_61 : (gl_implication62 g M N zero identity previous u₁ succ add) := by
    simpa only [gl_implication62] using row_61_rule
  -- chapter_237_line_60: GL tag equality1.
  have row_60 : (gl_implication62 g M N zero identity previous b succ add) := by
    have equality_source := row_61
    have equality_step_1 := row_67
    revert equality_source
    revert equality_step_1
    generalize u₁ = equality_name_1
    generalize b = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_237_line_59: GL tag expansion.
  have row_59 : ((gl_fXY g M N) → ((gl_and0 zero identity g previous b M succ add) → (gl_existence2 M N zero identity previous b succ add))) := by
    simpa only [gl_implication62] using (row_60)
  -- chapter_237_line_58: GL tag implication.
  have row_58 : (gl_existence1 N previous m mul) := by
    apply row_159
    exact row_82
    exact row_137
  -- chapter_237_line_57: GL tag expansion.
  have row_57 : (¬ (∀ (e : α), ((N e) → (¬ (mul previous m e))))) := by
    simpa only [gl_existence1] using (row_58)
  have exists_row_57 : ∃ (e : α), ((N e) ∧ (mul previous m e)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_57
      intro e counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨e, counterexample_premise_0, counterexample_head⟩
  obtain ⟨e, witness_row_57⟩ := exists_row_57
  -- chapter_237_line_56: GL tag disintegration.
  have row_56 : (mul previous m e) := by
    exact witness_row_57.2
  -- chapter_237_line_55: GL tag expansion for integration.
  have row_55 : ((gl_fold N succ add add identity zero previous u₁) ↔ (¬ (∀ (M : GLSet α), ((gl_interval N add zero previous M) → (¬ (gl_existence2 M N zero identity previous u₁ succ add)))))) := by
    exact Iff.rfl
  -- chapter_237_line_54_rule: GL tag reformulation for integration >[].
  have row_54_rule : ((gl_interval N add zero previous M) → ((gl_existence2 M N zero identity previous u₁ succ add) → (gl_fold N succ add add identity zero previous u₁))) := by
    intro integration_premise_1
    intro integration_premise_2
    apply (row_55).2
    intro universal_counterexample
    exact universal_counterexample M integration_premise_1 integration_premise_2
  -- chapter_237_line_54: GL tag reformulation for integration >[].
  have row_54 : (gl_implication66 N add zero previous M identity u₁ succ add) := by
    simpa only [gl_implication66] using row_54_rule
  -- chapter_237_line_53: GL tag equality1.
  have row_53 : (gl_implication66 N add zero previous M identity b succ add) := by
    have equality_source := row_54
    have equality_step_1 := row_67
    revert equality_source
    revert equality_step_1
    generalize u₁ = equality_name_1
    generalize b = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_237_line_52: GL tag expansion.
  have row_52 : ((gl_interval N add zero previous M) → ((gl_existence2 M N zero identity previous b succ add) → (gl_fold N succ add add identity zero previous b))) := by
    simpa only [gl_implication66] using (row_53)
  -- chapter_237_line_51: GL tag expansion for integration.
  have row_51 : ((gl_implication58 zero identity g) ↔ (∀ (t₁ : α), ((identity zero t₁) → (g zero t₁)))) := by
    exact Iff.rfl
  -- chapter_237_line_50: GL tag premise element.
  have row_50 : (∀ (t₁ : α), ((identity zero t₁) → (identity zero t₁))) := by
    intro t₁
    intro scope_premise_1
    exact scope_premise_1
  -- chapter_237_line_49: GL tag implication.
  have row_49 : (∀ (t₁ : α), ((identity zero t₁) → (f zero t₁))) := by
    intro t₁
    intro scope_premise_1
    have scoped_fact_2 := row_50 t₁ scope_premise_1
    apply row_147
    exact scoped_fact_2
  -- chapter_237_line_48: GL tag implication.
  have row_48 : (∀ (t₁ : α), ((identity zero t₁) → (g zero t₁))) := by
    intro t₁
    intro scope_premise_1
    have scoped_fact_3 := row_49 t₁ scope_premise_1
    apply row_93
    exact row_89
    exact scoped_fact_3
  -- chapter_237_line_47: GL tag validity name.
  have row_47 : (gl_implication58 zero identity g) := by
    simpa only [gl_implication58] using (row_48)
  -- chapter_237_line_46: GL tag expansion for integration.
  have row_46 : ((gl_implication59 M succ g identity add) ↔ (∀ (u : α), ((M u) → (∀ (x : α), ((succ u x) → ((M x) → (∀ (y₁ : α), ((g u y₁) → (∀ (z₁ : α), ((identity x z₁) → (∀ (t : α), ((add y₁ z₁ t) → (g x t))))))))))))) := by
    exact Iff.rfl
  -- chapter_237_line_45: GL tag premise element.
  have row_45 : (∀ (u : α), ((M u) → (∀ (x : α), ((succ u x) → ((M x) → (∀ (y₁ : α), ((g u y₁) → (∀ (z₁ : α), ((identity x z₁) → (∀ (t : α), ((add y₁ z₁ t) → (M x)))))))))))) := by
    intro u
    intro scope_premise_1
    intro x
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro t
    intro scope_premise_6
    exact scope_premise_3
  -- chapter_237_line_44: GL tag implication.
  have row_44 : (∀ (u : α), ((M u) → (∀ (x : α), ((succ u x) → ((M x) → (∀ (y₁ : α), ((g u y₁) → (∀ (z₁ : α), ((identity x z₁) → (∀ (t : α), ((add y₁ z₁ t) → (X x)))))))))))) := by
    intro u
    intro scope_premise_1
    intro x
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro t
    intro scope_premise_6
    have scoped_fact_2 := row_45 u scope_premise_1 x scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 t scope_premise_6
    apply row_116
    exact scoped_fact_2
  -- chapter_237_line_43: GL tag premise element.
  have row_43 : (∀ (u : α), ((M u) → (∀ (x : α), ((succ u x) → ((M x) → (∀ (y₁ : α), ((g u y₁) → (∀ (z₁ : α), ((identity x z₁) → (∀ (t : α), ((add y₁ z₁ t) → (M u)))))))))))) := by
    intro u
    intro scope_premise_1
    intro x
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro t
    intro scope_premise_6
    exact scope_premise_1
  -- chapter_237_line_42: GL tag implication.
  have row_42 : (∀ (u : α), ((M u) → (∀ (x : α), ((succ u x) → ((M x) → (∀ (y₁ : α), ((g u y₁) → (∀ (z₁ : α), ((identity x z₁) → (∀ (t : α), ((add y₁ z₁ t) → (X u)))))))))))) := by
    intro u
    intro scope_premise_1
    intro x
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro t
    intro scope_premise_6
    have scoped_fact_2 := row_43 u scope_premise_1 x scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 t scope_premise_6
    apply row_116
    exact scoped_fact_2
  -- chapter_237_line_41: GL tag premise element.
  have row_41 : (∀ (u : α), ((M u) → (∀ (x : α), ((succ u x) → ((M x) → (∀ (y₁ : α), ((g u y₁) → (∀ (z₁ : α), ((identity x z₁) → (∀ (t : α), ((add y₁ z₁ t) → (g u y₁)))))))))))) := by
    intro u
    intro scope_premise_1
    intro x
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro t
    intro scope_premise_6
    exact scope_premise_4
  -- chapter_237_line_40: GL tag implication.
  have row_40 : (∀ (u : α), ((M u) → (∀ (x : α), ((succ u x) → ((M x) → (∀ (y₁ : α), ((g u y₁) → (∀ (z₁ : α), ((identity x z₁) → (∀ (t : α), ((add y₁ z₁ t) → (f u y₁)))))))))))) := by
    intro u
    intro scope_premise_1
    intro x
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro t
    intro scope_premise_6
    have scoped_fact_2 := row_41 u scope_premise_1 x scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 t scope_premise_6
    apply row_95
    exact scoped_fact_2
  -- chapter_237_line_39: GL tag premise element.
  have row_39 : (∀ (u : α), ((M u) → (∀ (x : α), ((succ u x) → ((M x) → (∀ (y₁ : α), ((g u y₁) → (∀ (z₁ : α), ((identity x z₁) → (∀ (t : α), ((add y₁ z₁ t) → (identity x z₁)))))))))))) := by
    intro u
    intro scope_premise_1
    intro x
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro t
    intro scope_premise_6
    exact scope_premise_5
  -- chapter_237_line_38: GL tag premise element.
  have row_38 : (∀ (u : α), ((M u) → (∀ (x : α), ((succ u x) → ((M x) → (∀ (y₁ : α), ((g u y₁) → (∀ (z₁ : α), ((identity x z₁) → (∀ (t : α), ((add y₁ z₁ t) → (add y₁ z₁ t)))))))))))) := by
    intro u
    intro scope_premise_1
    intro x
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro t
    intro scope_premise_6
    exact scope_premise_6
  -- chapter_237_line_37: GL tag premise element.
  have row_37 : (∀ (u : α), ((M u) → (∀ (x : α), ((succ u x) → ((M x) → (∀ (y₁ : α), ((g u y₁) → (∀ (z₁ : α), ((identity x z₁) → (∀ (t : α), ((add y₁ z₁ t) → (succ u x)))))))))))) := by
    intro u
    intro scope_premise_1
    intro x
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro t
    intro scope_premise_6
    exact scope_premise_2
  -- chapter_237_line_36: GL tag implication.
  have row_36 : (∀ (u : α), ((M u) → (∀ (x : α), ((succ u x) → ((M x) → (∀ (y₁ : α), ((g u y₁) → (∀ (z₁ : α), ((identity x z₁) → (∀ (t : α), ((add y₁ z₁ t) → (f x t)))))))))))) := by
    intro u
    intro scope_premise_1
    intro x
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro t
    intro scope_premise_6
    have scoped_fact_2 := row_42 u scope_premise_1 x scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 t scope_premise_6
    have scoped_fact_3 := row_37 u scope_premise_1 x scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 t scope_premise_6
    have scoped_fact_4 := row_44 u scope_premise_1 x scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 t scope_premise_6
    have scoped_fact_5 := row_40 u scope_premise_1 x scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 t scope_premise_6
    have scoped_fact_6 := row_39 u scope_premise_1 x scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 t scope_premise_6
    have scoped_fact_7 := row_38 u scope_premise_1 x scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 t scope_premise_6
    apply row_145
    exact scoped_fact_2
    exact scoped_fact_3
    exact scoped_fact_4
    exact scoped_fact_5
    exact scoped_fact_6
    exact scoped_fact_7
  -- chapter_237_line_35: GL tag implication.
  have row_35 : (∀ (u : α), ((M u) → (∀ (x : α), ((succ u x) → ((M x) → (∀ (y₁ : α), ((g u y₁) → (∀ (z₁ : α), ((identity x z₁) → (∀ (t : α), ((add y₁ z₁ t) → (gl_preorder N add x previous)))))))))))) := by
    intro u
    intro scope_premise_1
    intro x
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro t
    intro scope_premise_6
    have scoped_fact_2 := row_45 u scope_premise_1 x scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 t scope_premise_6
    apply row_114
    exact scoped_fact_2
  -- chapter_237_line_34: GL tag implication.
  have row_34 : (∀ (u : α), ((M u) → (∀ (x : α), ((succ u x) → ((M x) → (∀ (y₁ : α), ((g u y₁) → (∀ (z₁ : α), ((identity x z₁) → (∀ (t : α), ((add y₁ z₁ t) → (g x t)))))))))))) := by
    intro u
    intro scope_premise_1
    intro x
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro t
    intro scope_premise_6
    have scoped_fact_2 := row_35 u scope_premise_1 x scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 t scope_premise_6
    have scoped_fact_3 := row_36 u scope_premise_1 x scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 t scope_premise_6
    apply row_93
    exact scoped_fact_2
    exact scoped_fact_3
  -- chapter_237_line_33: GL tag validity name.
  have row_33 : (gl_implication59 M succ g identity add) := by
    simpa only [gl_implication59] using (row_34)
  -- chapter_237_line_32: GL tag implication.
  have row_32 : (gl_and0 zero identity g previous b M succ add) := by
    apply row_63
    exact row_47
    exact row_84
    exact row_33
  -- chapter_237_line_31: GL tag implication.
  have row_31 : (gl_existence2 M N zero identity previous b succ add) := by
    apply row_59
    exact row_88
    exact row_32
  -- chapter_237_line_30: GL tag implication.
  have row_30 : (gl_fold N succ add add identity zero previous b) := by
    apply row_52
    exact row_123
    exact row_31
  -- chapter_237_line_29: GL tag implication.
  have row_29 : (mul two b e) := by
    apply row_154
    exact row_56
    exact row_30
    exact row_155
  -- chapter_237_line_28: GL tag implication.
  have row_28 : (f previous b) := by
    apply row_95
    exact row_84
  -- chapter_237_line_27: GL tag implication.
  have row_27 : (gl_existence1 N b m add) := by
    apply row_171
    exact row_83
    exact row_137
  -- chapter_237_line_26: GL tag expansion.
  have row_26 : (¬ (∀ (a : α), ((N a) → (¬ (add b m a))))) := by
    simpa only [gl_existence1] using (row_27)
  have exists_row_26 : ∃ (a : α), ((N a) ∧ (add b m a)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_26
      intro a counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨a, counterexample_premise_0, counterexample_head⟩
  obtain ⟨a, witness_row_26⟩ := exists_row_26
  -- chapter_237_line_25: GL tag disintegration.
  have row_25 : (add b m a) := by
    exact witness_row_26.2
  -- chapter_237_line_24: GL tag equality1.
  have row_24 : (add b z a) := by
    have equality_source := row_25
    have equality_step_1 := row_126
    revert equality_source
    revert equality_step_1
    generalize m = equality_name_1
    generalize z = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_237_line_23: GL tag implication.
  have row_23 : (f m a) := by
    apply row_145
    exact row_111
    exact row_155
    exact row_132
    exact row_28
    exact row_125
    exact row_24
  -- chapter_237_line_22: GL tag implication.
  have row_22 : (a = p) := by
    apply row_135
    exact row_132
    exact row_23
    exact row_144
  -- chapter_237_line_21: GL tag equality1.
  have row_21 : (add b m p) := by
    have equality_source := row_25
    have equality_step_1 := row_22
    revert equality_source
    revert equality_step_1
    generalize a = equality_name_1
    generalize p = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_237_line_20: GL tag anchor handling.
  have row_20 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact row_187
  -- chapter_237_line_19: GL tag theorem.
  have row_19 := gauss_source_118 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_237_line_18: GL tag implication.
  have row_18 : (mul m previous e) := by
    apply row_19
    exact row_56
  -- chapter_237_line_17: GL tag implication.
  have row_17 : (N two) := by
    apply row_163
    exact row_181
  -- chapter_237_line_16: GL tag implication.
  have row_16 : (gl_existence1 N m two mul) := by
    apply row_159
    exact row_137
    exact row_17
  -- chapter_237_line_15: GL tag implication grouping.
  have row_15 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (gl_and20 «x̃» N «ỹ» N))) := by
    have auxiliary_source_1 := row_165
    have auxiliary_source_2 := row_163
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_premise
    exact ⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise)⟩
  -- chapter_237_line_14: GL tag implication.
  have row_14 : (gl_and20 zero N one N) := by
    apply row_15
    exact row_180
  -- chapter_237_line_13: GL tag expansion.
  have row_13 : ((N zero) ∧ (N one)) := by
    simpa only [gl_and20] using (row_14)
  -- chapter_237_line_12: GL tag disintegration.
  have row_12 : (N one) := by
    exact row_13.2
  -- chapter_237_line_11: GL tag expansion for integration.
  have row_11 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_237_line_10_rule: GL tag reformulation for integration and.
  have row_10_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_237_line_10: GL tag reformulation for integration and.
  have row_10 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_10_rule
  -- chapter_237_line_9: GL tag expansion.
  have row_9 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_10)
  -- chapter_237_line_8: GL tag implication.
  have row_8 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_9
    exact row_179
    exact row_180
  have rule_row_7 := peano_source_044 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_237_line_7: GL tag implication.
  have row_7 : (add previous one m) := by
    apply rule_row_7
    exact row_155
  -- chapter_237_line_6: GL tag implication.
  have row_6 : (add previous two y) := by
    apply row_176
    exact row_12
    exact row_181
    exact row_7
    exact row_156
  -- chapter_237_line_5: GL tag expansion.
  have row_5 : (¬ (∀ (d : α), ((N d) → (¬ (mul m two d))))) := by
    simpa only [gl_existence1] using (row_16)
  have exists_row_5 : ∃ (d : α), ((N d) ∧ (mul m two d)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_5
      intro d counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨d, counterexample_premise_0, counterexample_head⟩
  obtain ⟨d, witness_row_5⟩ := exists_row_5
  -- chapter_237_line_4: GL tag disintegration.
  have row_4 : (mul m two d) := by
    exact witness_row_5.2
  have rule_row_3 := peano_source_009 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_237_line_3: GL tag implication.
  have row_3 : (add e d c) := by
    apply rule_row_3
    exact row_18
    exact row_4
    exact row_158
    exact row_6
  have rule_row_2 := peano_source_065 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_237_line_2: GL tag implication.
  have row_2 : (mul two m d) := by
    apply rule_row_2
    exact row_4
  have rule_row_1 := peano_source_095 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_237_line_1: GL tag implication.
  have row_1 : (mul two p c) := by
    apply rule_row_1
    exact row_3
    exact row_21
    exact row_29
    exact row_2
  exact row_1

theorem gauss_source_125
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
    have typingRule := gauss_source_125_induction_typing N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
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
    have zeroRule := gauss_source_125_check_zero N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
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
    have stepRule := gauss_source_125_check_induction_condition N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
    exact stepRule c induction_m p induction_n y step_premise_1 step_premise_2 step_premise_3 step_induction_assumption_1 step_induction_assumption_2
  have inductionProperty : (∀ (y : α) (c : α), ((mul m y c) → (∀ (p : α), ((gl_fold N succ add add identity zero m p) → ((succ m y) → (mul two p c)))))) := by
    exact relationalInduction
      (fun induction_value => (∀ (y : α) (c : α), ((mul induction_value y c) → (∀ (p : α), ((gl_fold N succ add add identity zero induction_value p) → ((succ induction_value y) → (mul two p c)))))))
      m
      inductionBase
      inductionStep
      inductionMember
  exact inductionProperty y c premise_1 p premise_2 premise_3

private theorem gauss_source_153_induction_typing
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
  -- chapter_267_line_5: GL tag task formulation.
  have row_5 : (gl_fold N succ add add identity zero m p) := by
    exact assumption_5
  -- chapter_267_line_4: GL tag expansion.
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
  -- chapter_267_line_3: GL tag disintegration.
  have row_3 : (gl_interval N add zero m X) := by
    exact witness_row_4.1
  -- chapter_267_line_2: GL tag expansion.
  have row_2 : (((((gl_implication41 X N add zero) ∧ (gl_implication42 X N add m)) ∧ (gl_implication43 N add zero m X)) ∧ (N zero)) ∧ (N m)) := by
    simpa only [gl_interval] using (row_3)
  -- chapter_267_line_1: GL tag disintegration.
  have row_1 : (N m) := by
    exact row_2.2
  exact row_1

private theorem gauss_source_153_check_zero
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
  -- chapter_268_line_73: GL tag task formulation.
  have row_73 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_268_line_72: GL tag expansion.
  have row_72 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_73)
  -- chapter_268_line_71: GL tag disintegration.
  have row_71 : (gl_identity N identity) := by
    exact row_72.2
  -- chapter_268_line_70: GL tag expansion.
  have row_70 : (((gl_implication0 identity N) ∧ (gl_implication30 identity)) ∧ (gl_implication31 N identity)) := by
    simpa only [gl_identity] using (row_71)
  -- chapter_268_line_69: GL tag disintegration.
  have row_69 : (gl_implication31 N identity) := by
    exact row_70.2
  -- chapter_268_line_68: GL tag expansion.
  have row_68 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((«x̃» = «ỹ») → (identity «x̃» «ỹ»))))) := by
    simpa only [gl_implication31] using (row_69)
  -- chapter_268_line_67: GL tag disintegration.
  have row_67 : (succ zero one) := by
    exact row_72.1.1.2
  -- chapter_268_line_66: GL tag disintegration.
  have row_66 : (succ one two) := by
    exact row_72.1.2
  -- chapter_268_line_65: GL tag disintegration.
  have row_65 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_72.1.1.1
  -- chapter_268_line_64: GL tag expansion.
  have row_64 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_65)
  -- chapter_268_line_63: GL tag disintegration.
  have row_63 : (N zero) := by
    exact row_64.1.1.1.1.1.1.1.1.1.1.1.1.1
  -- chapter_268_line_62: GL tag disintegration.
  have row_62 : (gl_fXYZ add N N N) := by
    exact row_64.1.1.1.1.1.1.1.1.1.2
  -- chapter_268_line_61: GL tag expansion.
  have row_61 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_62)
  -- chapter_268_line_60: GL tag disintegration.
  have row_60 : (gl_implication18 N N N add) := by
    exact row_61.1.2
  -- chapter_268_line_59: GL tag expansion.
  have row_59 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_60)
  -- chapter_268_line_58: GL tag disintegration.
  have row_58 : (gl_implication21 N zero add) := by
    exact row_64.1.1.1.1.1.1.1.1.2
  -- chapter_268_line_57: GL tag expansion.
  have row_57 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_58)
  -- chapter_268_line_56: GL tag disintegration.
  have row_56 : (gl_fXY succ N N) := by
    exact row_64.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_268_line_55: GL tag expansion.
  have row_55 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_56)
  -- chapter_268_line_54: GL tag disintegration.
  have row_54 : (gl_implication1 succ N) := by
    exact row_55.1.1.2
  -- chapter_268_line_53: GL tag expansion.
  have row_53 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_54)
  -- chapter_268_line_52: GL tag disintegration.
  have row_52 : (gl_implication0 succ N) := by
    exact row_55.1.1.1
  -- chapter_268_line_51: GL tag expansion.
  have row_51 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_52)
  -- chapter_268_line_50: GL tag disintegration.
  have row_50 : (gl_implication26 zero N mul) := by
    exact row_64.1.1.2
  -- chapter_268_line_49: GL tag expansion.
  have row_49 : (∀ («c̃» : α), ((«c̃» = zero) → (∀ («ã» : α), ((N «ã») → ((N «c̃») → (mul «ã» zero «c̃»)))))) := by
    simpa only [gl_implication26] using (row_50)
  -- chapter_268_line_48: GL tag task formulation.
  have row_48 : (mul y m c) := by
    exact assumption_48
  -- chapter_268_line_47: GL tag task formulation.
  have row_47 : (gl_fold N succ add add identity zero m p) := by
    exact assumption_47
  -- chapter_268_line_46: GL tag recursion.
  have row_46 : (m = zero) := by
    exact assumption_46
  -- chapter_268_line_45: GL tag implication grouping.
  have row_45 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (gl_and20 «x̃» N «ỹ» N))) := by
    have auxiliary_source_1 := row_51
    have auxiliary_source_2 := row_53
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_premise
    exact ⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise)⟩
  -- chapter_268_line_44: GL tag implication.
  have row_44 : (gl_and20 one N two N) := by
    apply row_45
    exact row_66
  -- chapter_268_line_43: GL tag expansion.
  have row_43 : ((N one) ∧ (N two)) := by
    simpa only [gl_and20] using (row_44)
  -- chapter_268_line_42: GL tag disintegration.
  have row_42 : (N two) := by
    exact row_43.2
  -- chapter_268_line_41: GL tag expansion.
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
  -- chapter_268_line_40: GL tag disintegration.
  have row_40 : (gl_interval N add zero m X) := by
    exact witness_row_41.1
  -- chapter_268_line_39: GL tag expansion.
  have row_39 : (((((gl_implication41 X N add zero) ∧ (gl_implication42 X N add m)) ∧ (gl_implication43 N add zero m X)) ∧ (N zero)) ∧ (N m)) := by
    simpa only [gl_interval] using (row_40)
  -- chapter_268_line_38: GL tag disintegration.
  have row_38 : (N m) := by
    exact row_39.2
  -- chapter_268_line_37: GL tag disintegration.
  have row_37 : (gl_existence2 X N zero identity m p succ add) := by
    exact witness_row_41.2
  -- chapter_268_line_36: GL tag expansion.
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
  -- chapter_268_line_35: GL tag disintegration.
  have row_35 : (gl_and0 zero identity f m p X succ add) := by
    exact witness_row_36.2
  -- chapter_268_line_34: GL tag expansion.
  have row_34 : (((gl_implication58 zero identity f) ∧ (f m p)) ∧ (gl_implication59 X succ f identity add)) := by
    simpa only [gl_and0] using (row_35)
  -- chapter_268_line_33: GL tag disintegration.
  have row_33 : (gl_implication58 zero identity f) := by
    exact row_34.1.1
  -- chapter_268_line_32: GL tag expansion.
  have row_32 : (∀ («ỹ» : α), ((identity zero «ỹ») → (f zero «ỹ»))) := by
    simpa only [gl_implication58] using (row_33)
  -- chapter_268_line_31: GL tag disintegration.
  have row_31 : (gl_fXY f X N) := by
    exact witness_row_36.1
  -- chapter_268_line_30: GL tag expansion.
  have row_30 : ((((gl_implication0 f X) ∧ (gl_implication1 f N)) ∧ (gl_implication6 X N f)) ∧ (gl_implication7 X f)) := by
    simpa only [gl_fXY] using (row_31)
  -- chapter_268_line_29: GL tag disintegration.
  have row_29 : (gl_implication7 X f) := by
    exact row_30.2
  -- chapter_268_line_28: GL tag expansion.
  have row_28 : (∀ («x̃» : α), ((X «x̃») → (∀ («ỹ» : α), ((f «x̃» «ỹ») → (∀ («z̃» : α), ((f «x̃» «z̃») → («ỹ» = «z̃»))))))) := by
    simpa only [gl_implication7] using (row_29)
  -- chapter_268_line_27: GL tag disintegration.
  have row_27 : (gl_implication0 f X) := by
    exact row_30.1.1.1
  -- chapter_268_line_26: GL tag expansion.
  have row_26 : (∀ («x̃» : α) («ỹ» : α), ((f «x̃» «ỹ») → (X «x̃»))) := by
    simpa only [gl_implication0] using (row_27)
  -- chapter_268_line_25: GL tag disintegration.
  have row_25 : (f m p) := by
    exact row_34.1.2
  -- chapter_268_line_24: GL tag implication.
  have row_24 : (mul two zero m) := by
    apply row_49
    exact row_46
    exact row_42
    exact row_38
  -- chapter_268_line_23: GL tag equality1.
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
  -- chapter_268_line_22: GL tag implication.
  have row_22 : (gl_existence1 N m zero add) := by
    apply row_59
    exact row_38
    exact row_63
  -- chapter_268_line_21: GL tag expansion.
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
  -- chapter_268_line_20: GL tag disintegration.
  have row_20 : (add m zero z) := by
    exact witness_row_21.2
  -- chapter_268_line_19: GL tag implication.
  have row_19 : (m = z) := by
    apply row_57
    exact row_38
    exact row_20
  -- chapter_268_line_18: GL tag implication.
  have row_18 : (identity m z) := by
    apply row_68
    exact row_38
    exact row_19
  -- chapter_268_line_17: GL tag symmetry of equality.
  have row_17 : (z = m) := by
    exact Eq.symm row_19
  -- chapter_268_line_16: GL tag equality1.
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
  -- chapter_268_line_15: GL tag implication.
  have row_15 : (f zero m) := by
    apply row_32
    exact row_16
  -- chapter_268_line_14: GL tag implication.
  have row_14 : (X m) := by
    apply row_26
    exact row_25
  -- chapter_268_line_13: GL tag equality1.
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
  -- chapter_268_line_12: GL tag equality1.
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
  -- chapter_268_line_11: GL tag implication.
  have row_11 : (m = p) := by
    apply row_28
    exact row_13
    exact row_15
    exact row_12
  -- chapter_268_line_10: GL tag symmetry of equality.
  have row_10 : (zero = m) := by
    exact Eq.symm row_46
  -- chapter_268_line_9: GL tag equality2.
  have row_9 : (zero = p) := by
    exact Eq.trans row_10 row_11
  -- chapter_268_line_8: GL tag expansion for integration.
  have row_8 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_268_line_7_rule: GL tag reformulation for integration and.
  have row_7_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_268_line_7: GL tag reformulation for integration and.
  have row_7 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_7_rule
  -- chapter_268_line_6: GL tag expansion.
  have row_6 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_7)
  -- chapter_268_line_5: GL tag implication.
  have row_5 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_6
    exact row_65
    exact row_67
  have rule_row_4 := peano_source_065 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_268_line_4: GL tag implication.
  have row_4 : (mul m y c) := by
    apply rule_row_4
    exact row_48
  -- chapter_268_line_3: GL tag equality1.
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
  have rule_row_2 := peano_source_052 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_268_line_2: GL tag implication.
  have row_2 : (zero = c) := by
    apply rule_row_2
    exact row_3
  -- chapter_268_line_1: GL tag equality1.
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

private theorem gauss_source_153_check_induction_condition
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
    (assumption_156 : (mul y m c))
    (assumption_155 : (gl_fold N succ add add identity zero m p))
    (assumption_154 : (succ m y))
    (assumption_153 : (succ previous m))
    (assumption_152 : (∀ («ỹ» : α) («c̃» : α), ((mul «ỹ» previous «c̃») → (∀ («p̃» : α), ((gl_fold N succ add add identity zero previous «p̃») → ((succ previous «ỹ») → (mul two «p̃» «c̃»)))))))
    : (mul two p c) := by
  -- chapter_269_line_185: GL tag task formulation.
  have row_185 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_269_line_184: GL tag expansion.
  have row_184 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_185)
  -- chapter_269_line_183: GL tag disintegration.
  have row_183 : (gl_identity N identity) := by
    exact row_184.2
  -- chapter_269_line_182: GL tag expansion.
  have row_182 : (((gl_implication0 identity N) ∧ (gl_implication30 identity)) ∧ (gl_implication31 N identity)) := by
    simpa only [gl_identity] using (row_183)
  -- chapter_269_line_181: GL tag disintegration.
  have row_181 : (gl_implication31 N identity) := by
    exact row_182.2
  -- chapter_269_line_180: GL tag expansion.
  have row_180 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((«x̃» = «ỹ») → (identity «x̃» «ỹ»))))) := by
    simpa only [gl_implication31] using (row_181)
  -- chapter_269_line_179: GL tag disintegration.
  have row_179 : (succ one two) := by
    exact row_184.1.2
  -- chapter_269_line_178: GL tag disintegration.
  have row_178 : (succ zero one) := by
    exact row_184.1.1.2
  -- chapter_269_line_177: GL tag disintegration.
  have row_177 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_184.1.1.1
  -- chapter_269_line_176: GL tag expansion.
  have row_176 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_177)
  -- chapter_269_line_175: GL tag disintegration.
  have row_175 : (gl_implication24 N succ add) := by
    exact row_176.1.1.1.1.1.2
  -- chapter_269_line_174: GL tag expansion.
  have row_174 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («z̃» : α), ((succ «c̃» «z̃») → (add «ã» «ỹ» «z̃»))))))))) := by
    simpa only [gl_implication24] using (row_175)
  -- chapter_269_line_173: GL tag disintegration.
  have row_173 : (N zero) := by
    exact row_176.1.1.1.1.1.1.1.1.1.1.1.1.1
  -- chapter_269_line_172: GL tag disintegration.
  have row_172 : (gl_fXYZ add N N N) := by
    exact row_176.1.1.1.1.1.1.1.1.1.2
  -- chapter_269_line_171: GL tag expansion.
  have row_171 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_172)
  -- chapter_269_line_170: GL tag disintegration.
  have row_170 : (gl_implication18 N N N add) := by
    exact row_171.1.2
  -- chapter_269_line_169: GL tag expansion.
  have row_169 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_170)
  -- chapter_269_line_168: GL tag disintegration.
  have row_168 : (gl_implication21 N zero add) := by
    exact row_176.1.1.1.1.1.1.1.1.2
  -- chapter_269_line_167: GL tag expansion.
  have row_167 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_168)
  -- chapter_269_line_166: GL tag disintegration.
  have row_166 : (gl_fXY succ N N) := by
    exact row_176.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_269_line_165: GL tag expansion.
  have row_165 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_166)
  -- chapter_269_line_164: GL tag disintegration.
  have row_164 : (gl_implication0 succ N) := by
    exact row_165.1.1.1
  -- chapter_269_line_163: GL tag expansion.
  have row_163 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_164)
  -- chapter_269_line_162: GL tag disintegration.
  have row_162 : (gl_implication1 succ N) := by
    exact row_165.1.1.2
  -- chapter_269_line_161: GL tag expansion.
  have row_161 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_162)
  -- chapter_269_line_160: GL tag disintegration.
  have row_160 : (gl_fXYZ mul N N N) := by
    exact row_176.1.1.1.1.2
  -- chapter_269_line_159: GL tag expansion.
  have row_159 : (((((gl_implication11 mul N) ∧ (gl_implication12 mul N)) ∧ (gl_implication13 mul N)) ∧ (gl_implication18 N N N mul)) ∧ (gl_implication19 N N mul)) := by
    simpa only [gl_fXYZ] using (row_160)
  -- chapter_269_line_158: GL tag disintegration.
  have row_158 : (gl_implication18 N N N mul) := by
    exact row_159.1.2
  -- chapter_269_line_157: GL tag expansion.
  have row_157 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» mul))))) := by
    simpa only [gl_implication18] using (row_158)
  -- chapter_269_line_156: GL tag task formulation.
  have row_156 : (mul y m c) := by
    exact assumption_156
  -- chapter_269_line_155: GL tag task formulation.
  have row_155 : (gl_fold N succ add add identity zero m p) := by
    exact assumption_155
  -- chapter_269_line_154: GL tag task formulation.
  have row_154 : (succ m y) := by
    exact assumption_154
  -- chapter_269_line_153: GL tag recursion.
  have row_153 : (succ previous m) := by
    exact assumption_153
  -- chapter_269_line_152: GL tag recursion.
  have row_152 : (∀ («ỹ» : α) («c̃» : α), ((mul «ỹ» previous «c̃») → (∀ («p̃» : α), ((gl_fold N succ add add identity zero previous «p̃») → ((succ previous «ỹ») → (mul two «p̃» «c̃»)))))) := by
    exact assumption_152
  -- chapter_269_line_151: GL tag expansion.
  have row_151 : (¬ (∀ (X : GLSet α), ((gl_interval N add zero m X) → (¬ (gl_existence2 X N zero identity m p succ add))))) := by
    simpa only [gl_fold] using (row_155)
  have exists_row_151 : ∃ (X : GLSet α), ((gl_interval N add zero m X) ∧ (gl_existence2 X N zero identity m p succ add)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_151
      intro X counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨X, counterexample_premise_0, counterexample_head⟩
  obtain ⟨X, witness_row_151⟩ := exists_row_151
  -- chapter_269_line_150: GL tag disintegration.
  have row_150 : (gl_existence2 X N zero identity m p succ add) := by
    exact witness_row_151.2
  -- chapter_269_line_149: GL tag expansion.
  have row_149 : (¬ (∀ (f : GLBinaryRelation α), ((gl_fXY f X N) → (¬ (gl_and0 zero identity f m p X succ add))))) := by
    simpa only [gl_existence2] using (row_150)
  have exists_row_149 : ∃ (f : GLBinaryRelation α), ((gl_fXY f X N) ∧ (gl_and0 zero identity f m p X succ add)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_149
      intro f counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨f, counterexample_premise_0, counterexample_head⟩
  obtain ⟨f, witness_row_149⟩ := exists_row_149
  -- chapter_269_line_148: GL tag disintegration.
  have row_148 : (gl_and0 zero identity f m p X succ add) := by
    exact witness_row_149.2
  -- chapter_269_line_147: GL tag expansion.
  have row_147 : (((gl_implication58 zero identity f) ∧ (f m p)) ∧ (gl_implication59 X succ f identity add)) := by
    simpa only [gl_and0] using (row_148)
  -- chapter_269_line_146: GL tag disintegration.
  have row_146 : (gl_implication58 zero identity f) := by
    exact row_147.1.1
  -- chapter_269_line_145: GL tag expansion.
  have row_145 : (∀ («ỹ» : α), ((identity zero «ỹ») → (f zero «ỹ»))) := by
    simpa only [gl_implication58] using (row_146)
  -- chapter_269_line_144: GL tag disintegration.
  have row_144 : (gl_implication59 X succ f identity add) := by
    exact row_147.2
  -- chapter_269_line_143: GL tag expansion.
  have row_143 : (∀ («x̃» : α), ((X «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → ((X «ỹ») → (∀ («z̃» : α), ((f «x̃» «z̃») → (∀ («t̃» : α), ((identity «ỹ» «t̃») → (∀ («c̃» : α), ((add «z̃» «t̃» «c̃») → (f «ỹ» «c̃»)))))))))))) := by
    simpa only [gl_implication59] using (row_144)
  -- chapter_269_line_142: GL tag disintegration.
  have row_142 : (f m p) := by
    exact row_147.1.2
  -- chapter_269_line_141: GL tag disintegration.
  have row_141 : (gl_fXY f X N) := by
    exact witness_row_149.1
  -- chapter_269_line_140: GL tag expansion.
  have row_140 : ((((gl_implication0 f X) ∧ (gl_implication1 f N)) ∧ (gl_implication6 X N f)) ∧ (gl_implication7 X f)) := by
    simpa only [gl_fXY] using (row_141)
  -- chapter_269_line_139: GL tag disintegration.
  have row_139 : (gl_implication0 f X) := by
    exact row_140.1.1.1
  -- chapter_269_line_138: GL tag expansion.
  have row_138 : (∀ («x̃» : α) («ỹ» : α), ((f «x̃» «ỹ») → (X «x̃»))) := by
    simpa only [gl_implication0] using (row_139)
  -- chapter_269_line_137: GL tag disintegration.
  have row_137 : (gl_interval N add zero m X) := by
    exact witness_row_151.1
  -- chapter_269_line_136: GL tag expansion.
  have row_136 : (((((gl_implication41 X N add zero) ∧ (gl_implication42 X N add m)) ∧ (gl_implication43 N add zero m X)) ∧ (N zero)) ∧ (N m)) := by
    simpa only [gl_interval] using (row_137)
  -- chapter_269_line_135: GL tag disintegration.
  have row_135 : (N m) := by
    exact row_136.2
  -- chapter_269_line_134: GL tag disintegration.
  have row_134 : (gl_implication7 X f) := by
    exact row_140.2
  -- chapter_269_line_133: GL tag expansion.
  have row_133 : (∀ («x̃» : α), ((X «x̃») → (∀ («ỹ» : α), ((f «x̃» «ỹ») → (∀ («z̃» : α), ((f «x̃» «z̃») → («ỹ» = «z̃»))))))) := by
    simpa only [gl_implication7] using (row_134)
  -- chapter_269_line_132: GL tag disintegration.
  have row_132 : (gl_implication6 X N f) := by
    exact row_140.1.2
  -- chapter_269_line_131: GL tag expansion.
  have row_131 : (∀ («x̃» : α), ((X «x̃») → (gl_existence0 N «x̃» f))) := by
    simpa only [gl_implication6] using (row_132)
  -- chapter_269_line_130: GL tag implication.
  have row_130 : (X m) := by
    apply row_138
    exact row_142
  -- chapter_269_line_129: GL tag theorem.
  have row_129 := gauss_source_115 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_269_line_128: GL tag implication.
  have row_128 : (gl_existence7 N add X previous zero) := by
    apply row_129
    exact row_153
    exact row_137
  -- chapter_269_line_127: GL tag implication.
  have row_127 : (gl_existence1 N m zero add) := by
    apply row_169
    exact row_135
    exact row_173
  -- chapter_269_line_126: GL tag expansion.
  have row_126 : (¬ (∀ (z : α), ((N z) → (¬ (add m zero z))))) := by
    simpa only [gl_existence1] using (row_127)
  have exists_row_126 : ∃ (z : α), ((N z) ∧ (add m zero z)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_126
      intro z counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨z, counterexample_premise_0, counterexample_head⟩
  obtain ⟨z, witness_row_126⟩ := exists_row_126
  -- chapter_269_line_125: GL tag disintegration.
  have row_125 : (add m zero z) := by
    exact witness_row_126.2
  -- chapter_269_line_124: GL tag implication.
  have row_124 : (m = z) := by
    apply row_167
    exact row_135
    exact row_125
  -- chapter_269_line_123: GL tag implication.
  have row_123 : (identity m z) := by
    apply row_180
    exact row_135
    exact row_124
  -- chapter_269_line_122: GL tag expansion.
  have row_122 : (¬ (∀ (M : GLSet α), ((gl_limitSet N add X previous M) → (¬ (gl_interval N add zero previous M))))) := by
    simpa only [gl_existence7] using (row_128)
  have exists_row_122 : ∃ (M : GLSet α), ((gl_limitSet N add X previous M) ∧ (gl_interval N add zero previous M)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_122
      intro M counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨M, counterexample_premise_0, counterexample_head⟩
  obtain ⟨M, witness_row_122⟩ := exists_row_122
  -- chapter_269_line_121: GL tag disintegration.
  have row_121 : (gl_interval N add zero previous M) := by
    exact witness_row_122.2
  -- chapter_269_line_120: GL tag expansion.
  have row_120 : (((((gl_implication41 M N add zero) ∧ (gl_implication42 M N add previous)) ∧ (gl_implication43 N add zero previous M)) ∧ (N zero)) ∧ (N previous)) := by
    simpa only [gl_interval] using (row_121)
  -- chapter_269_line_119: GL tag disintegration.
  have row_119 : (gl_implication41 M N add zero) := by
    exact row_120.1.1.1.1
  -- chapter_269_line_118: GL tag expansion.
  have row_118 : (∀ («m̃» : α), ((M «m̃») → (gl_preorder N add zero «m̃»))) := by
    simpa only [gl_implication41] using (row_119)
  -- chapter_269_line_117: GL tag disintegration.
  have row_117 : (gl_limitSet N add X previous M) := by
    exact witness_row_122.1
  -- chapter_269_line_116: GL tag expansion.
  have row_116 : (((gl_subset M X) ∧ (gl_implication42 M N add previous)) ∧ (gl_implication79 X N add previous M)) := by
    simpa only [gl_limitSet] using (row_117)
  -- chapter_269_line_115: GL tag disintegration.
  have row_115 : (gl_subset M X) := by
    exact row_116.1.1
  -- chapter_269_line_114: GL tag expansion.
  have row_114 : (∀ («x̃» : α), ((M «x̃») → (X «x̃»))) := by
    simpa only [gl_subset] using (row_115)
  -- chapter_269_line_113: GL tag disintegration.
  have row_113 : (gl_implication42 M N add previous) := by
    exact row_116.1.2
  -- chapter_269_line_112: GL tag expansion.
  have row_112 : (∀ («ñ» : α), ((M «ñ») → (gl_preorder N add «ñ» previous))) := by
    simpa only [gl_implication42] using (row_113)
  -- chapter_269_line_111: GL tag theorem.
  have row_111 := gauss_source_121 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_269_line_110: GL tag implication.
  have row_110 : (M previous) := by
    apply row_111
    exact row_121
  -- chapter_269_line_109: GL tag implication.
  have row_109 : (X previous) := by
    apply row_114
    exact row_110
  -- chapter_269_line_108: GL tag theorem.
  have row_108 := gauss_source_120 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_269_line_107: GL tag implication.
  have row_107 : (gl_sequence N add zero m f) := by
    apply row_108
    exact row_141
    exact row_137
  -- chapter_269_line_106: GL tag theorem.
  have row_106 := gauss_source_117 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_269_line_105: GL tag implication.
  have row_105 : (gl_existence11 N add previous f zero) := by
    apply row_106
    exact row_153
    exact row_107
  -- chapter_269_line_104: GL tag expansion.
  have row_104 : (¬ (∀ (g : GLBinaryRelation α), ((gl_limitSequence N add previous f g) → (¬ (gl_sequence N add zero previous g))))) := by
    simpa only [gl_existence11] using (row_105)
  have exists_row_104 : ∃ (g : GLBinaryRelation α), ((gl_limitSequence N add previous f g) ∧ (gl_sequence N add zero previous g)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_104
      intro g counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨g, counterexample_premise_0, counterexample_head⟩
  obtain ⟨g, witness_row_104⟩ := exists_row_104
  -- chapter_269_line_103: GL tag disintegration.
  have row_103 : (gl_limitSequence N add previous f g) := by
    exact witness_row_104.1
  -- chapter_269_line_102: GL tag expansion.
  have row_102 : (((gl_implication74 g N add previous) ∧ (gl_implication75 g f)) ∧ (gl_implication76 N add previous f g)) := by
    simpa only [gl_limitSequence] using (row_103)
  -- chapter_269_line_101: GL tag disintegration.
  have row_101 : (gl_sequence N add zero previous g) := by
    exact witness_row_104.2
  -- chapter_269_line_100: GL tag expansion.
  have row_100 : (¬ (∀ (Y : GLSet α), ((gl_interval N add zero previous Y) → (¬ (gl_fXY g Y N))))) := by
    simpa only [gl_sequence] using (row_101)
  have exists_row_100 : ∃ (Y : GLSet α), ((gl_interval N add zero previous Y) ∧ (gl_fXY g Y N)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_100
      intro Y counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨Y, counterexample_premise_0, counterexample_head⟩
  obtain ⟨Y, witness_row_100⟩ := exists_row_100
  -- chapter_269_line_99: GL tag disintegration.
  have row_99 : (gl_interval N add zero previous Y) := by
    exact witness_row_100.1
  -- chapter_269_line_98: GL tag disintegration.
  have row_98 : (gl_fXY g Y N) := by
    exact witness_row_100.2
  -- chapter_269_line_97: GL tag expansion.
  have row_97 : ((((gl_implication0 g Y) ∧ (gl_implication1 g N)) ∧ (gl_implication6 Y N g)) ∧ (gl_implication7 Y g)) := by
    simpa only [gl_fXY] using (row_98)
  -- chapter_269_line_96: GL tag disintegration.
  have row_96 : (gl_implication6 Y N g) := by
    exact row_97.1.2
  -- chapter_269_line_95: GL tag expansion.
  have row_95 : (∀ («x̃» : α), ((Y «x̃») → (gl_existence0 N «x̃» g))) := by
    simpa only [gl_implication6] using (row_96)
  -- chapter_269_line_94: GL tag disintegration.
  have row_94 : (gl_implication75 g f) := by
    exact row_102.1.2
  -- chapter_269_line_93: GL tag expansion.
  have row_93 : (∀ («x̃» : α) («ỹ» : α), ((g «x̃» «ỹ») → (f «x̃» «ỹ»))) := by
    simpa only [gl_implication75] using (row_94)
  -- chapter_269_line_92: GL tag disintegration.
  have row_92 : (gl_implication76 N add previous f g) := by
    exact row_102.2
  -- chapter_269_line_91: GL tag expansion.
  have row_91 : (∀ («ñ» : α), ((gl_preorder N add «ñ» previous) → (∀ («ỹ» : α), ((f «ñ» «ỹ») → (g «ñ» «ỹ»))))) := by
    simpa only [gl_implication76] using (row_92)
  -- chapter_269_line_90: GL tag disintegration.
  have row_90 : (gl_implication7 Y g) := by
    exact row_97.2
  -- chapter_269_line_89: GL tag expansion.
  have row_89 : (∀ («x̃» : α), ((Y «x̃») → (∀ («ỹ» : α), ((g «x̃» «ỹ») → (∀ («z̃» : α), ((g «x̃» «z̃») → («ỹ» = «z̃»))))))) := by
    simpa only [gl_implication7] using (row_90)
  -- chapter_269_line_88: GL tag theorem.
  have row_88 := gauss_source_119 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_269_line_87: GL tag implication.
  have row_87 : (gl_preorder N add zero previous) := by
    apply row_118
    exact row_110
  -- chapter_269_line_86: GL tag implication.
  have row_86 : (gl_fXY g M N) := by
    apply row_88
    exact row_121
    exact row_101
  -- chapter_269_line_85: GL tag implication.
  have row_85 : (Y previous) := by
    apply row_111
    exact row_99
  -- chapter_269_line_84: GL tag implication.
  have row_84 : (gl_existence0 N previous g) := by
    apply row_95
    exact row_85
  -- chapter_269_line_83: GL tag expansion.
  have row_83 : (¬ (∀ (b : α), ((N b) → (¬ (g previous b))))) := by
    simpa only [gl_existence0] using (row_84)
  have exists_row_83 : ∃ (b : α), ((N b) ∧ (g previous b)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_83
      intro b counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨b, counterexample_premise_0, counterexample_head⟩
  obtain ⟨b, witness_row_83⟩ := exists_row_83
  -- chapter_269_line_82: GL tag disintegration.
  have row_82 : (g previous b) := by
    exact witness_row_83.2
  -- chapter_269_line_81: GL tag disintegration.
  have row_81 : (N b) := by
    exact witness_row_83.1
  -- chapter_269_line_80: GL tag implication.
  have row_80 : (N previous) := by
    apply row_163
    exact row_153
  -- chapter_269_line_79: GL tag implication.
  have row_79 : (gl_existence1 N previous zero add) := by
    apply row_169
    exact row_80
    exact row_173
  -- chapter_269_line_78: GL tag expansion.
  have row_78 : (¬ (∀ (x₁ : α), ((N x₁) → (¬ (add previous zero x₁))))) := by
    simpa only [gl_existence1] using (row_79)
  have exists_row_78 : ∃ (x₁ : α), ((N x₁) ∧ (add previous zero x₁)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_78
      intro x₁ counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨x₁, counterexample_premise_0, counterexample_head⟩
  obtain ⟨x₁, witness_row_78⟩ := exists_row_78
  -- chapter_269_line_77: GL tag disintegration.
  have row_77 : (add previous zero x₁) := by
    exact witness_row_78.2
  -- chapter_269_line_76: GL tag implication.
  have row_76 : (previous = x₁) := by
    apply row_167
    exact row_80
    exact row_77
  -- chapter_269_line_75: GL tag equality1.
  have row_75 : (gl_interval N add zero x₁ M) := by
    have equality_source := row_121
    have equality_step_1 := row_76
    revert equality_source
    revert equality_step_1
    generalize previous = equality_name_1
    generalize x₁ = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_269_line_74: GL tag implication.
  have row_74 : (M x₁) := by
    apply row_111
    exact row_75
  -- chapter_269_line_73: GL tag implication.
  have row_73 : (gl_preorder N add x₁ previous) := by
    apply row_112
    exact row_74
  -- chapter_269_line_72: GL tag implication.
  have row_72 : (gl_existence0 N previous f) := by
    apply row_131
    exact row_109
  -- chapter_269_line_71: GL tag expansion.
  have row_71 : (¬ (∀ (u₁ : α), ((N u₁) → (¬ (f previous u₁))))) := by
    simpa only [gl_existence0] using (row_72)
  have exists_row_71 : ∃ (u₁ : α), ((N u₁) ∧ (f previous u₁)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_71
      intro u₁ counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨u₁, counterexample_premise_0, counterexample_head⟩
  obtain ⟨u₁, witness_row_71⟩ := exists_row_71
  -- chapter_269_line_70: GL tag disintegration.
  have row_70 : (f previous u₁) := by
    exact witness_row_71.2
  -- chapter_269_line_69: GL tag equality1.
  have row_69 : (f x₁ u₁) := by
    have equality_source := row_70
    have equality_step_1 := row_76
    revert equality_source
    revert equality_step_1
    generalize previous = equality_name_1
    generalize x₁ = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_269_line_68: GL tag implication.
  have row_68 : (g x₁ u₁) := by
    apply row_91
    exact row_73
    exact row_69
  -- chapter_269_line_67: GL tag symmetry of equality.
  have row_67 : (x₁ = previous) := by
    exact Eq.symm row_76
  -- chapter_269_line_66: GL tag equality1.
  have row_66 : (g previous u₁) := by
    have equality_source := row_68
    have equality_step_1 := row_67
    revert equality_source
    revert equality_step_1
    generalize x₁ = equality_name_1
    generalize previous = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_269_line_65: GL tag implication.
  have row_65 : (u₁ = b) := by
    apply row_89
    exact row_85
    exact row_66
    exact row_82
  -- chapter_269_line_64: GL tag expansion for integration.
  have row_64 : ((gl_and0 zero identity g previous u₁ M succ add) ↔ (((gl_implication58 zero identity g) ∧ (g previous u₁)) ∧ (gl_implication59 M succ g identity add))) := by
    exact Iff.rfl
  -- chapter_269_line_63_rule: GL tag reformulation for integration and.
  have row_63_rule : ((gl_implication58 zero identity g) → ((g previous u₁) → ((gl_implication59 M succ g identity add) → (gl_and0 zero identity g previous u₁ M succ add)))) := by
    intro integration_premise_1
    intro integration_premise_2
    intro integration_premise_3
    simp only [gl_and0]
    exact ⟨⟨integration_premise_1, integration_premise_2⟩, integration_premise_3⟩
  -- chapter_269_line_63: GL tag reformulation for integration and.
  have row_63 : (gl_implication60 zero identity g previous u₁ M succ add) := by
    simpa only [gl_implication60] using row_63_rule
  -- chapter_269_line_62: GL tag equality1.
  have row_62 : (gl_implication60 zero identity g previous b M succ add) := by
    have equality_source := row_63
    have equality_step_1 := row_65
    revert equality_source
    revert equality_step_1
    generalize u₁ = equality_name_1
    generalize b = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_269_line_61: GL tag expansion.
  have row_61 : ((gl_implication58 zero identity g) → ((g previous b) → ((gl_implication59 M succ g identity add) → (gl_and0 zero identity g previous b M succ add)))) := by
    simpa only [gl_implication60] using (row_62)
  -- chapter_269_line_60: GL tag expansion for integration.
  have row_60 : ((gl_existence2 M N zero identity previous u₁ succ add) ↔ (¬ (∀ (g : GLBinaryRelation α), ((gl_fXY g M N) → (¬ (gl_and0 zero identity g previous u₁ M succ add)))))) := by
    exact Iff.rfl
  -- chapter_269_line_59_rule: GL tag reformulation for integration >[].
  have row_59_rule : ((gl_fXY g M N) → ((gl_and0 zero identity g previous u₁ M succ add) → (gl_existence2 M N zero identity previous u₁ succ add))) := by
    intro integration_premise_1
    intro integration_premise_2
    apply (row_60).2
    intro universal_counterexample
    exact universal_counterexample g integration_premise_1 integration_premise_2
  -- chapter_269_line_59: GL tag reformulation for integration >[].
  have row_59 : (gl_implication62 g M N zero identity previous u₁ succ add) := by
    simpa only [gl_implication62] using row_59_rule
  -- chapter_269_line_58: GL tag equality1.
  have row_58 : (gl_implication62 g M N zero identity previous b succ add) := by
    have equality_source := row_59
    have equality_step_1 := row_65
    revert equality_source
    revert equality_step_1
    generalize u₁ = equality_name_1
    generalize b = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_269_line_57: GL tag expansion.
  have row_57 : ((gl_fXY g M N) → ((gl_and0 zero identity g previous b M succ add) → (gl_existence2 M N zero identity previous b succ add))) := by
    simpa only [gl_implication62] using (row_58)
  -- chapter_269_line_56: GL tag implication.
  have row_56 : (gl_existence1 N m previous mul) := by
    apply row_157
    exact row_135
    exact row_80
  -- chapter_269_line_55: GL tag expansion.
  have row_55 : (¬ (∀ (e : α), ((N e) → (¬ (mul m previous e))))) := by
    simpa only [gl_existence1] using (row_56)
  have exists_row_55 : ∃ (e : α), ((N e) ∧ (mul m previous e)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_55
      intro e counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨e, counterexample_premise_0, counterexample_head⟩
  obtain ⟨e, witness_row_55⟩ := exists_row_55
  -- chapter_269_line_54: GL tag disintegration.
  have row_54 : (mul m previous e) := by
    exact witness_row_55.2
  -- chapter_269_line_53: GL tag expansion for integration.
  have row_53 : ((gl_fold N succ add add identity zero previous u₁) ↔ (¬ (∀ (M : GLSet α), ((gl_interval N add zero previous M) → (¬ (gl_existence2 M N zero identity previous u₁ succ add)))))) := by
    exact Iff.rfl
  -- chapter_269_line_52_rule: GL tag reformulation for integration >[].
  have row_52_rule : ((gl_interval N add zero previous M) → ((gl_existence2 M N zero identity previous u₁ succ add) → (gl_fold N succ add add identity zero previous u₁))) := by
    intro integration_premise_1
    intro integration_premise_2
    apply (row_53).2
    intro universal_counterexample
    exact universal_counterexample M integration_premise_1 integration_premise_2
  -- chapter_269_line_52: GL tag reformulation for integration >[].
  have row_52 : (gl_implication66 N add zero previous M identity u₁ succ add) := by
    simpa only [gl_implication66] using row_52_rule
  -- chapter_269_line_51: GL tag equality1.
  have row_51 : (gl_implication66 N add zero previous M identity b succ add) := by
    have equality_source := row_52
    have equality_step_1 := row_65
    revert equality_source
    revert equality_step_1
    generalize u₁ = equality_name_1
    generalize b = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_269_line_50: GL tag expansion.
  have row_50 : ((gl_interval N add zero previous M) → ((gl_existence2 M N zero identity previous b succ add) → (gl_fold N succ add add identity zero previous b))) := by
    simpa only [gl_implication66] using (row_51)
  -- chapter_269_line_49: GL tag expansion for integration.
  have row_49 : ((gl_implication58 zero identity g) ↔ (∀ (t₁ : α), ((identity zero t₁) → (g zero t₁)))) := by
    exact Iff.rfl
  -- chapter_269_line_48: GL tag premise element.
  have row_48 : (∀ (t₁ : α), ((identity zero t₁) → (identity zero t₁))) := by
    intro t₁
    intro scope_premise_1
    exact scope_premise_1
  -- chapter_269_line_47: GL tag implication.
  have row_47 : (∀ (t₁ : α), ((identity zero t₁) → (f zero t₁))) := by
    intro t₁
    intro scope_premise_1
    have scoped_fact_2 := row_48 t₁ scope_premise_1
    apply row_145
    exact scoped_fact_2
  -- chapter_269_line_46: GL tag implication.
  have row_46 : (∀ (t₁ : α), ((identity zero t₁) → (g zero t₁))) := by
    intro t₁
    intro scope_premise_1
    have scoped_fact_3 := row_47 t₁ scope_premise_1
    apply row_91
    exact row_87
    exact scoped_fact_3
  -- chapter_269_line_45: GL tag validity name.
  have row_45 : (gl_implication58 zero identity g) := by
    simpa only [gl_implication58] using (row_46)
  -- chapter_269_line_44: GL tag expansion for integration.
  have row_44 : ((gl_implication59 M succ g identity add) ↔ (∀ (u : α), ((M u) → (∀ (x : α), ((succ u x) → ((M x) → (∀ (y₁ : α), ((g u y₁) → (∀ (z₁ : α), ((identity x z₁) → (∀ (t : α), ((add y₁ z₁ t) → (g x t))))))))))))) := by
    exact Iff.rfl
  -- chapter_269_line_43: GL tag premise element.
  have row_43 : (∀ (u : α), ((M u) → (∀ (x : α), ((succ u x) → ((M x) → (∀ (y₁ : α), ((g u y₁) → (∀ (z₁ : α), ((identity x z₁) → (∀ (t : α), ((add y₁ z₁ t) → (M x)))))))))))) := by
    intro u
    intro scope_premise_1
    intro x
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro t
    intro scope_premise_6
    exact scope_premise_3
  -- chapter_269_line_42: GL tag implication.
  have row_42 : (∀ (u : α), ((M u) → (∀ (x : α), ((succ u x) → ((M x) → (∀ (y₁ : α), ((g u y₁) → (∀ (z₁ : α), ((identity x z₁) → (∀ (t : α), ((add y₁ z₁ t) → (X x)))))))))))) := by
    intro u
    intro scope_premise_1
    intro x
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro t
    intro scope_premise_6
    have scoped_fact_2 := row_43 u scope_premise_1 x scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 t scope_premise_6
    apply row_114
    exact scoped_fact_2
  -- chapter_269_line_41: GL tag premise element.
  have row_41 : (∀ (u : α), ((M u) → (∀ (x : α), ((succ u x) → ((M x) → (∀ (y₁ : α), ((g u y₁) → (∀ (z₁ : α), ((identity x z₁) → (∀ (t : α), ((add y₁ z₁ t) → (M u)))))))))))) := by
    intro u
    intro scope_premise_1
    intro x
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro t
    intro scope_premise_6
    exact scope_premise_1
  -- chapter_269_line_40: GL tag implication.
  have row_40 : (∀ (u : α), ((M u) → (∀ (x : α), ((succ u x) → ((M x) → (∀ (y₁ : α), ((g u y₁) → (∀ (z₁ : α), ((identity x z₁) → (∀ (t : α), ((add y₁ z₁ t) → (X u)))))))))))) := by
    intro u
    intro scope_premise_1
    intro x
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro t
    intro scope_premise_6
    have scoped_fact_2 := row_41 u scope_premise_1 x scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 t scope_premise_6
    apply row_114
    exact scoped_fact_2
  -- chapter_269_line_39: GL tag premise element.
  have row_39 : (∀ (u : α), ((M u) → (∀ (x : α), ((succ u x) → ((M x) → (∀ (y₁ : α), ((g u y₁) → (∀ (z₁ : α), ((identity x z₁) → (∀ (t : α), ((add y₁ z₁ t) → (g u y₁)))))))))))) := by
    intro u
    intro scope_premise_1
    intro x
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro t
    intro scope_premise_6
    exact scope_premise_4
  -- chapter_269_line_38: GL tag implication.
  have row_38 : (∀ (u : α), ((M u) → (∀ (x : α), ((succ u x) → ((M x) → (∀ (y₁ : α), ((g u y₁) → (∀ (z₁ : α), ((identity x z₁) → (∀ (t : α), ((add y₁ z₁ t) → (f u y₁)))))))))))) := by
    intro u
    intro scope_premise_1
    intro x
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro t
    intro scope_premise_6
    have scoped_fact_2 := row_39 u scope_premise_1 x scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 t scope_premise_6
    apply row_93
    exact scoped_fact_2
  -- chapter_269_line_37: GL tag premise element.
  have row_37 : (∀ (u : α), ((M u) → (∀ (x : α), ((succ u x) → ((M x) → (∀ (y₁ : α), ((g u y₁) → (∀ (z₁ : α), ((identity x z₁) → (∀ (t : α), ((add y₁ z₁ t) → (identity x z₁)))))))))))) := by
    intro u
    intro scope_premise_1
    intro x
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro t
    intro scope_premise_6
    exact scope_premise_5
  -- chapter_269_line_36: GL tag premise element.
  have row_36 : (∀ (u : α), ((M u) → (∀ (x : α), ((succ u x) → ((M x) → (∀ (y₁ : α), ((g u y₁) → (∀ (z₁ : α), ((identity x z₁) → (∀ (t : α), ((add y₁ z₁ t) → (add y₁ z₁ t)))))))))))) := by
    intro u
    intro scope_premise_1
    intro x
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro t
    intro scope_premise_6
    exact scope_premise_6
  -- chapter_269_line_35: GL tag premise element.
  have row_35 : (∀ (u : α), ((M u) → (∀ (x : α), ((succ u x) → ((M x) → (∀ (y₁ : α), ((g u y₁) → (∀ (z₁ : α), ((identity x z₁) → (∀ (t : α), ((add y₁ z₁ t) → (succ u x)))))))))))) := by
    intro u
    intro scope_premise_1
    intro x
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro t
    intro scope_premise_6
    exact scope_premise_2
  -- chapter_269_line_34: GL tag implication.
  have row_34 : (∀ (u : α), ((M u) → (∀ (x : α), ((succ u x) → ((M x) → (∀ (y₁ : α), ((g u y₁) → (∀ (z₁ : α), ((identity x z₁) → (∀ (t : α), ((add y₁ z₁ t) → (f x t)))))))))))) := by
    intro u
    intro scope_premise_1
    intro x
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro t
    intro scope_premise_6
    have scoped_fact_2 := row_40 u scope_premise_1 x scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 t scope_premise_6
    have scoped_fact_3 := row_35 u scope_premise_1 x scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 t scope_premise_6
    have scoped_fact_4 := row_42 u scope_premise_1 x scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 t scope_premise_6
    have scoped_fact_5 := row_38 u scope_premise_1 x scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 t scope_premise_6
    have scoped_fact_6 := row_37 u scope_premise_1 x scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 t scope_premise_6
    have scoped_fact_7 := row_36 u scope_premise_1 x scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 t scope_premise_6
    apply row_143
    exact scoped_fact_2
    exact scoped_fact_3
    exact scoped_fact_4
    exact scoped_fact_5
    exact scoped_fact_6
    exact scoped_fact_7
  -- chapter_269_line_33: GL tag implication.
  have row_33 : (∀ (u : α), ((M u) → (∀ (x : α), ((succ u x) → ((M x) → (∀ (y₁ : α), ((g u y₁) → (∀ (z₁ : α), ((identity x z₁) → (∀ (t : α), ((add y₁ z₁ t) → (gl_preorder N add x previous)))))))))))) := by
    intro u
    intro scope_premise_1
    intro x
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro t
    intro scope_premise_6
    have scoped_fact_2 := row_43 u scope_premise_1 x scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 t scope_premise_6
    apply row_112
    exact scoped_fact_2
  -- chapter_269_line_32: GL tag implication.
  have row_32 : (∀ (u : α), ((M u) → (∀ (x : α), ((succ u x) → ((M x) → (∀ (y₁ : α), ((g u y₁) → (∀ (z₁ : α), ((identity x z₁) → (∀ (t : α), ((add y₁ z₁ t) → (g x t)))))))))))) := by
    intro u
    intro scope_premise_1
    intro x
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro t
    intro scope_premise_6
    have scoped_fact_2 := row_33 u scope_premise_1 x scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 t scope_premise_6
    have scoped_fact_3 := row_34 u scope_premise_1 x scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 t scope_premise_6
    apply row_91
    exact scoped_fact_2
    exact scoped_fact_3
  -- chapter_269_line_31: GL tag validity name.
  have row_31 : (gl_implication59 M succ g identity add) := by
    simpa only [gl_implication59] using (row_32)
  -- chapter_269_line_30: GL tag implication.
  have row_30 : (gl_and0 zero identity g previous b M succ add) := by
    apply row_61
    exact row_45
    exact row_82
    exact row_31
  -- chapter_269_line_29: GL tag implication.
  have row_29 : (gl_existence2 M N zero identity previous b succ add) := by
    apply row_57
    exact row_86
    exact row_30
  -- chapter_269_line_28: GL tag implication.
  have row_28 : (gl_fold N succ add add identity zero previous b) := by
    apply row_50
    exact row_121
    exact row_29
  -- chapter_269_line_27: GL tag implication.
  have row_27 : (mul two b e) := by
    apply row_152
    exact row_54
    exact row_28
    exact row_153
  -- chapter_269_line_26: GL tag implication.
  have row_26 : (f previous b) := by
    apply row_93
    exact row_82
  -- chapter_269_line_25: GL tag implication.
  have row_25 : (gl_existence1 N b m add) := by
    apply row_169
    exact row_81
    exact row_135
  -- chapter_269_line_24: GL tag expansion.
  have row_24 : (¬ (∀ (a : α), ((N a) → (¬ (add b m a))))) := by
    simpa only [gl_existence1] using (row_25)
  have exists_row_24 : ∃ (a : α), ((N a) ∧ (add b m a)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_24
      intro a counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨a, counterexample_premise_0, counterexample_head⟩
  obtain ⟨a, witness_row_24⟩ := exists_row_24
  -- chapter_269_line_23: GL tag disintegration.
  have row_23 : (add b m a) := by
    exact witness_row_24.2
  -- chapter_269_line_22: GL tag equality1.
  have row_22 : (add b z a) := by
    have equality_source := row_23
    have equality_step_1 := row_124
    revert equality_source
    revert equality_step_1
    generalize m = equality_name_1
    generalize z = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_269_line_21: GL tag implication.
  have row_21 : (f m a) := by
    apply row_143
    exact row_109
    exact row_153
    exact row_130
    exact row_26
    exact row_123
    exact row_22
  -- chapter_269_line_20: GL tag implication.
  have row_20 : (a = p) := by
    apply row_133
    exact row_130
    exact row_21
    exact row_142
  -- chapter_269_line_19: GL tag equality1.
  have row_19 : (add b m p) := by
    have equality_source := row_23
    have equality_step_1 := row_20
    revert equality_source
    revert equality_step_1
    generalize a = equality_name_1
    generalize p = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_269_line_18: GL tag implication.
  have row_18 : (N two) := by
    apply row_161
    exact row_179
  -- chapter_269_line_17: GL tag implication.
  have row_17 : (gl_existence1 N m two mul) := by
    apply row_157
    exact row_135
    exact row_18
  -- chapter_269_line_16: GL tag implication grouping.
  have row_16 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (gl_and20 «x̃» N «ỹ» N))) := by
    have auxiliary_source_1 := row_163
    have auxiliary_source_2 := row_161
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_premise
    exact ⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise)⟩
  -- chapter_269_line_15: GL tag implication.
  have row_15 : (gl_and20 zero N one N) := by
    apply row_16
    exact row_178
  -- chapter_269_line_14: GL tag expansion.
  have row_14 : ((N zero) ∧ (N one)) := by
    simpa only [gl_and20] using (row_15)
  -- chapter_269_line_13: GL tag disintegration.
  have row_13 : (N one) := by
    exact row_14.2
  -- chapter_269_line_12: GL tag expansion for integration.
  have row_12 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_269_line_11_rule: GL tag reformulation for integration and.
  have row_11_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_269_line_11: GL tag reformulation for integration and.
  have row_11 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_11_rule
  -- chapter_269_line_10: GL tag expansion.
  have row_10 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_11)
  -- chapter_269_line_9: GL tag implication.
  have row_9 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_10
    exact row_177
    exact row_178
  have rule_row_8 := peano_source_044 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_269_line_8: GL tag implication.
  have row_8 : (add previous one m) := by
    apply rule_row_8
    exact row_153
  -- chapter_269_line_7: GL tag implication.
  have row_7 : (add previous two y) := by
    apply row_174
    exact row_13
    exact row_179
    exact row_8
    exact row_154
  have rule_row_6 := peano_source_065 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_269_line_6: GL tag implication.
  have row_6 : (mul m y c) := by
    apply rule_row_6
    exact row_156
  -- chapter_269_line_5: GL tag expansion.
  have row_5 : (¬ (∀ (d : α), ((N d) → (¬ (mul m two d))))) := by
    simpa only [gl_existence1] using (row_17)
  have exists_row_5 : ∃ (d : α), ((N d) ∧ (mul m two d)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_5
      intro d counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨d, counterexample_premise_0, counterexample_head⟩
  obtain ⟨d, witness_row_5⟩ := exists_row_5
  -- chapter_269_line_4: GL tag disintegration.
  have row_4 : (mul m two d) := by
    exact witness_row_5.2
  have rule_row_3 := peano_source_009 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_269_line_3: GL tag implication.
  have row_3 : (add e d c) := by
    apply rule_row_3
    exact row_54
    exact row_4
    exact row_6
    exact row_7
  have rule_row_2 := peano_source_065 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_269_line_2: GL tag implication.
  have row_2 : (mul two m d) := by
    apply rule_row_2
    exact row_4
  have rule_row_1 := peano_source_095 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_269_line_1: GL tag implication.
  have row_1 : (mul two p c) := by
    apply rule_row_1
    exact row_3
    exact row_19
    exact row_27
    exact row_2
  exact row_1

theorem gauss_source_153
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
    have typingRule := gauss_source_153_induction_typing N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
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
    have zeroRule := gauss_source_153_check_zero N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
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
    have stepRule := gauss_source_153_check_induction_condition N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
    exact stepRule c induction_m p induction_n y step_premise_1 step_premise_2 step_premise_3 step_induction_assumption_1 step_induction_assumption_2
  have inductionProperty : (∀ (y : α) (c : α), ((mul y m c) → (∀ (p : α), ((gl_fold N succ add add identity zero m p) → ((succ m y) → (mul two p c)))))) := by
    exact relationalInduction
      (fun induction_value => (∀ (y : α) (c : α), ((mul y induction_value c) → (∀ (p : α), ((gl_fold N succ add add identity zero induction_value p) → ((succ induction_value y) → (mul two p c)))))))
      m
      inductionBase
      inductionStep
      inductionMember
  exact inductionProperty y c premise_1 p premise_2 premise_3

theorem gauss_source_154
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
  -- chapter_270_line_66: GL tag task formulation.
  have row_66 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_270_line_65: GL tag expansion.
  have row_65 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_66)
  -- chapter_270_line_64: GL tag disintegration.
  have row_64 : (succ one two) := by
    exact row_65.1.2
  -- chapter_270_line_63: GL tag disintegration.
  have row_63 : (succ zero one) := by
    exact row_65.1.1.2
  -- chapter_270_line_62: GL tag disintegration.
  have row_62 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_65.1.1.1
  -- chapter_270_line_61: GL tag expansion.
  have row_61 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_62)
  -- chapter_270_line_60: GL tag disintegration.
  have row_60 : (gl_implication23 N succ add) := by
    exact row_61.1.1.1.1.1.1.2
  -- chapter_270_line_59: GL tag expansion.
  have row_59 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («d̃» : α), ((add «ã» «ỹ» «d̃») → (succ «c̃» «d̃»))))))))) := by
    simpa only [gl_implication23] using (row_60)
  -- chapter_270_line_58: GL tag disintegration.
  have row_58 : (N zero) := by
    exact row_61.1.1.1.1.1.1.1.1.1.1.1.1.1
  -- chapter_270_line_57: GL tag disintegration.
  have row_57 : (gl_fXYZ add N N N) := by
    exact row_61.1.1.1.1.1.1.1.1.1.2
  -- chapter_270_line_56: GL tag expansion.
  have row_56 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_57)
  -- chapter_270_line_55: GL tag disintegration.
  have row_55 : (gl_implication18 N N N add) := by
    exact row_56.1.2
  -- chapter_270_line_54: GL tag expansion.
  have row_54 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_55)
  -- chapter_270_line_53: GL tag disintegration.
  have row_53 : (gl_implication21 N zero add) := by
    exact row_61.1.1.1.1.1.1.1.1.2
  -- chapter_270_line_52: GL tag expansion.
  have row_52 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_53)
  -- chapter_270_line_51: GL tag disintegration.
  have row_51 : (gl_fXY succ N N) := by
    exact row_61.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_270_line_50: GL tag expansion.
  have row_50 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_51)
  -- chapter_270_line_49: GL tag disintegration.
  have row_49 : (gl_implication1 succ N) := by
    exact row_50.1.1.2
  -- chapter_270_line_48: GL tag expansion.
  have row_48 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_49)
  -- chapter_270_line_47: GL tag disintegration.
  have row_47 : (gl_fXYZ mul N N N) := by
    exact row_61.1.1.1.1.2
  -- chapter_270_line_46: GL tag expansion.
  have row_46 : (((((gl_implication11 mul N) ∧ (gl_implication12 mul N)) ∧ (gl_implication13 mul N)) ∧ (gl_implication18 N N N mul)) ∧ (gl_implication19 N N mul)) := by
    simpa only [gl_fXYZ] using (row_47)
  -- chapter_270_line_45: GL tag disintegration.
  have row_45 : (gl_implication19 N N mul) := by
    exact row_46.2
  -- chapter_270_line_44: GL tag expansion.
  have row_44 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (∀ («c̃» : α), ((mul «ã» «b̃» «c̃») → (∀ («d̃» : α), ((mul «ã» «b̃» «d̃») → («c̃» = «d̃»))))))))) := by
    simpa only [gl_implication19] using (row_45)
  -- chapter_270_line_43: GL tag disintegration.
  have row_43 : (gl_implication18 N N N mul) := by
    exact row_46.1.2
  -- chapter_270_line_42: GL tag expansion.
  have row_42 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» mul))))) := by
    simpa only [gl_implication18] using (row_43)
  -- chapter_270_line_41: GL tag task formulation.
  have row_41 : (gl_fold N succ add add identity zero m p) := by
    exact premise_1
  -- chapter_270_line_40: GL tag task formulation.
  have row_40 : (succ m y) := by
    exact premise_2
  -- chapter_270_line_39: GL tag task formulation.
  have row_39 : (mul two p c) := by
    exact premise_3
  -- chapter_270_line_38: GL tag implication.
  have row_38 : (N y) := by
    apply row_48
    exact row_40
  -- chapter_270_line_37: GL tag implication.
  have row_37 : (N two) := by
    apply row_48
    exact row_64
  -- chapter_270_line_36: GL tag expansion.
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
  -- chapter_270_line_35: GL tag disintegration.
  have row_35 : (gl_interval N add zero m X) := by
    exact witness_row_36.1
  -- chapter_270_line_34: GL tag expansion.
  have row_34 : (((((gl_implication41 X N add zero) ∧ (gl_implication42 X N add m)) ∧ (gl_implication43 N add zero m X)) ∧ (N zero)) ∧ (N m)) := by
    simpa only [gl_interval] using (row_35)
  -- chapter_270_line_33: GL tag disintegration.
  have row_33 : (N m) := by
    exact row_34.2
  -- chapter_270_line_32: GL tag disintegration.
  have row_32 : (gl_existence2 X N zero identity m p succ add) := by
    exact witness_row_36.2
  -- chapter_270_line_31: GL tag expansion.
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
  -- chapter_270_line_30: GL tag disintegration.
  have row_30 : (gl_and0 zero identity f m p X succ add) := by
    exact witness_row_31.2
  -- chapter_270_line_29: GL tag expansion.
  have row_29 : (((gl_implication58 zero identity f) ∧ (f m p)) ∧ (gl_implication59 X succ f identity add)) := by
    simpa only [gl_and0] using (row_30)
  -- chapter_270_line_28: GL tag disintegration.
  have row_28 : (f m p) := by
    exact row_29.1.2
  -- chapter_270_line_27: GL tag disintegration.
  have row_27 : (gl_fXY f X N) := by
    exact witness_row_31.1
  -- chapter_270_line_26: GL tag expansion.
  have row_26 : ((((gl_implication0 f X) ∧ (gl_implication1 f N)) ∧ (gl_implication6 X N f)) ∧ (gl_implication7 X f)) := by
    simpa only [gl_fXY] using (row_27)
  -- chapter_270_line_25: GL tag disintegration.
  have row_25 : (gl_implication1 f N) := by
    exact row_26.1.1.2
  -- chapter_270_line_24: GL tag expansion.
  have row_24 : (∀ («x̃» : α) («ỹ» : α), ((f «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_25)
  -- chapter_270_line_23: GL tag implication.
  have row_23 : (gl_existence1 N y m mul) := by
    apply row_42
    exact row_38
    exact row_33
  -- chapter_270_line_22: GL tag implication.
  have row_22 : (gl_existence1 N m zero add) := by
    apply row_54
    exact row_33
    exact row_58
  -- chapter_270_line_21: GL tag expansion.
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
  -- chapter_270_line_20: GL tag disintegration.
  have row_20 : (add m zero n) := by
    exact witness_row_21.2
  -- chapter_270_line_19: GL tag implication.
  have row_19 : (m = n) := by
    apply row_52
    exact row_33
    exact row_20
  -- chapter_270_line_18: GL tag expansion.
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
  -- chapter_270_line_17: GL tag disintegration.
  have row_17 : (mul y m d) := by
    exact witness_row_18.2
  -- chapter_270_line_16: GL tag implication.
  have row_16 : (N p) := by
    apply row_24
    exact row_28
  -- chapter_270_line_15: GL tag equality1.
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
  -- chapter_270_line_14: GL tag expansion for integration.
  have row_14 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_270_line_13_rule: GL tag reformulation for integration and.
  have row_13_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_270_line_13: GL tag reformulation for integration and.
  have row_13 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_13_rule
  -- chapter_270_line_12: GL tag expansion.
  have row_12 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_13)
  -- chapter_270_line_11: GL tag implication.
  have row_11 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_12
    exact row_62
    exact row_63
  have rule_row_10 := peano_source_044 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_270_line_10: GL tag implication.
  have row_10 : (add m one y) := by
    apply rule_row_10
    exact row_40
  -- chapter_270_line_9: GL tag implication.
  have row_9 : (succ n y) := by
    apply row_59
    exact row_58
    exact row_63
    exact row_20
    exact row_10
  -- chapter_270_line_8: GL tag equality1.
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
  -- chapter_270_line_7: GL tag theorem.
  have row_7 := gauss_source_153 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_270_line_6: GL tag implication.
  have row_6 : (mul two p d) := by
    apply row_7
    exact row_15
    exact row_8
    exact row_9
  -- chapter_270_line_5: GL tag implication.
  have row_5 : (d = c) := by
    apply row_44
    exact row_37
    exact row_16
    exact row_6
    exact row_39
  -- chapter_270_line_4: GL tag anchor handling.
  have row_4 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact row_66
  -- chapter_270_line_3: GL tag theorem.
  have row_3 := gauss_source_118 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_270_line_2: GL tag implication.
  have row_2 : (mul m y d) := by
    apply row_3
    exact row_17
  -- chapter_270_line_1: GL tag equality1.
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
