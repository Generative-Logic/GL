/-
Generative Logic: A deterministic reasoning and knowledge generation engine.
Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
Licensed under the Business Source License 1.1 — see the LICENSE file.
Production use requires a commercial license — see https://generative-logic.com/license.
Contributions require CLA — see CONTRIBUTING.md.
-/

import GLExport.ProofSupport

namespace GLExport

universe u

def gl_and20 {α : Type u} (u_1 : α) (u_2 : GLSet α) (u_3 : α) (u_4 : GLSet α) : Prop :=
  ((u_2 u_1) ∧ (u_4 u_3))

def gl_and21 {α : Type u} (u_1 : α) (u_2 : GLSet α) (u_3 : α) (u_4 : GLSet α) (u_5 : α) (u_6 : GLSet α) : Prop :=
  (((u_2 u_1) ∧ (u_4 u_3)) ∧ (u_6 u_5))

def gl_and23 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) : Prop :=
  ((u_1 = u_2) ∧ (u_3 = u_4))

def gl_and24 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLTernaryRelation α) : Prop :=
  (((u_4 u_1 u_2 u_3) ∧ (u_4 u_5 u_6 u_7)) ∧ (u_9 u_7 u_8 u_3))

def gl_and31 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) : Prop :=
  (((u_1 = u_2) ∧ (u_3 = u_2)) ∧ (u_4 = u_2))

def gl_and32 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  (((u_1 = u_2) ∧ (u_3 = u_4)) ∧ (u_5 = u_2))

def gl_and34 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  (((((((u_1 = u_2) ∧ (u_3 = u_2)) ∧ (u_4 = u_2)) ∧ (u_5 = u_2)) ∧ (u_6 = u_2)) ∧ (u_7 = u_2)) ∧ (u_8 = u_2))

def gl_and35 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : α) : Prop :=
  (((((((u_1 = u_2) ∧ (u_3 = u_2)) ∧ (u_4 = u_2)) ∧ (u_5 = u_6)) ∧ (u_7 = u_6)) ∧ (u_8 = u_6)) ∧ (u_9 = u_6))

def gl_and36 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : α) : Prop :=
  (((((((u_1 = u_2) ∧ (u_3 = u_4)) ∧ (u_5 = u_2)) ∧ (u_6 = u_2)) ∧ (u_7 = u_2)) ∧ (u_8 = u_2)) ∧ (u_9 = u_2))

def gl_and37 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : α) : Prop :=
  (((((((u_1 = u_2) ∧ (u_3 = u_4)) ∧ (u_5 = u_2)) ∧ (u_6 = u_4)) ∧ (u_7 = u_4)) ∧ (u_8 = u_4)) ∧ (u_9 = u_4))

def gl_and38 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((((u_1 = u_2) ∧ (u_3 = u_2)) ∧ (u_4 = u_2)) ∧ (u_5 = u_2))

def gl_and39 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((((u_1 = u_2) ∧ (u_3 = u_4)) ∧ (u_5 = u_2)) ∧ (u_6 = u_4))

def gl_and40 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((((u_1 = u_2) ∧ (u_3 = u_2)) ∧ (u_4 = u_2)) ∧ (u_5 = u_6))

def gl_and41 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) : Prop :=
  ((((((u_1 = u_2) ∧ (u_3 = u_2)) ∧ (u_4 = u_2)) ∧ (u_5 = u_2)) ∧ (u_6 = u_2)) ∧ (u_7 = u_2))

def gl_and42 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  ((((((u_1 = u_2) ∧ (u_3 = u_2)) ∧ (u_4 = u_2)) ∧ (u_5 = u_2)) ∧ (u_6 = u_7)) ∧ (u_8 = u_2))

def gl_and43 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  ((((((u_1 = u_2) ∧ (u_3 = u_4)) ∧ (u_5 = u_2)) ∧ (u_6 = u_4)) ∧ (u_7 = u_2)) ∧ (u_8 = u_2))

def gl_and44 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  ((((((u_1 = u_2) ∧ (u_3 = u_2)) ∧ (u_4 = u_2)) ∧ (u_5 = u_6)) ∧ (u_7 = u_6)) ∧ (u_8 = u_6))

def gl_and5 {α : Type u} (u_1 : α) (u_2 : GLSet α) (u_3 : α) : Prop :=
  ((u_2 u_1) ∧ (u_1 = u_3))

def gl_coprime {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((u_4 x_1 x_2 u_5) → (∀ (x_3 : α), ((u_4 x_1 x_3 u_6) → (u_3 u_2 x_1)))))))

def gl_existence0 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (u_3 u_2 x_1)))))

def gl_existence1 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : α) (u_4 : GLTernaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (u_4 u_2 u_3 x_1)))))

def gl_existence36 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (u_5 u_3 x_1 u_4)))))

def gl_implication0 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLSet α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → (u_2 x_1)))

def gl_implication1 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLSet α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → (u_2 x_2)))

def gl_implication10 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((u_2 x_2 x_1) → (∀ (x_3 : α), ((u_2 x_3 x_1) → (x_2 = x_3)))))))

def gl_implication11 {α : Type u} (u_1 : GLTernaryRelation α) (u_2 : GLSet α) : Prop :=
  (∀ (x_1 : α) (x_2 : α) (x_3 : α), ((u_1 x_1 x_2 x_3) → (u_2 x_1)))

def gl_implication12 {α : Type u} (u_1 : GLTernaryRelation α) (u_2 : GLSet α) : Prop :=
  (∀ (x_1 : α) (x_2 : α) (x_3 : α), ((u_1 x_1 x_2 x_3) → (u_2 x_2)))

def gl_implication13 {α : Type u} (u_1 : GLTernaryRelation α) (u_2 : GLSet α) : Prop :=
  (∀ (x_1 : α) (x_2 : α) (x_3 : α), ((u_1 x_1 x_2 x_3) → (u_2 x_3)))

def gl_implication19 {α : Type u} (u_1 : GLSet α) (u_2 : GLSet α) (u_3 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((u_2 x_2) → (∀ (x_3 : α), ((u_3 x_1 x_2 x_3) → (∀ (x_4 : α), ((u_3 x_1 x_2 x_4) → (x_3 = x_4)))))))))

def gl_implication21 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((u_3 x_1 u_2 x_2) → (x_1 = x_2)))))

def gl_implication22 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((x_1 = x_2) → ((u_1 x_1) → ((u_1 x_2) → (u_3 x_1 u_2 x_2)))))

def gl_implication23 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((u_2 x_1 x_2) → (∀ (x_3 : α) (x_4 : α), ((u_3 x_3 x_1 x_4) → (∀ (x_5 : α), ((u_3 x_3 x_2 x_5) → (u_2 x_4 x_5)))))))))

def gl_implication24 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((u_2 x_1 x_2) → (∀ (x_3 : α) (x_4 : α), ((u_3 x_3 x_1 x_4) → (∀ (x_5 : α), ((u_2 x_4 x_5) → (u_3 x_3 x_2 x_5)))))))))

def gl_implication25 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((u_3 x_1 u_2 x_2) → (x_2 = u_2)))))

def gl_implication26 {α : Type u} (u_1 : α) (u_2 : GLSet α) (u_3 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α), ((x_1 = u_1) → (∀ (x_2 : α), ((u_2 x_2) → ((u_2 x_1) → (u_3 x_2 u_1 x_1))))))

def gl_implication27 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((u_2 x_1 x_2) → (∀ (x_3 : α) (x_4 : α), ((u_3 x_3 x_1 x_4) → (∀ (x_5 : α), ((u_4 x_4 x_3 x_5) → (u_3 x_3 x_2 x_5)))))))))

def gl_implication28 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((u_2 x_1 x_2) → (∀ (x_3 : α) (x_4 : α), ((u_3 x_3 x_1 x_4) → (∀ (x_5 : α), ((u_3 x_3 x_2 x_5) → (u_4 x_4 x_3 x_5)))))))))

def gl_implication30 {α : Type u} (u_1 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → (x_1 = x_2)))

def gl_implication31 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((x_1 = x_2) → (u_2 x_1 x_2)))))

def gl_implication38 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : GLSet α) : Prop :=
  (∀ (x_1 : α), ((u_3 u_1 x_1 u_2) → (¬ (u_4 x_1))))

def gl_implication4934 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) : Prop :=
  ((u_1 = u_2) → (u_3 = u_4))

def gl_implication5087 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) : Prop :=
  ((u_1 = u_2) → (u_3 = u_2))

def gl_implication5088 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) : Prop :=
  ((¬ (u_1 = u_2)) → (¬ (u_3 = u_2)))

def gl_implication58 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_2 u_1 x_1) → (u_3 u_1 x_1)))

def gl_implication59 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : GLBinaryRelation α) (u_5 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((u_2 x_1 x_2) → ((u_1 x_2) → (∀ (x_3 : α), ((u_3 x_1 x_3) → (∀ (x_4 : α), ((u_4 x_2 x_4) → (∀ (x_5 : α), ((u_5 x_3 x_4 x_5) → (u_3 x_2 x_5))))))))))))

def gl_implication6884 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → (x_1 = u_2)))

def gl_implication6885 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → (x_2 = u_2)))

def gl_implication6886 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((x_1 = u_1) → (∀ (x_2 : α), ((x_2 = u_2) → (u_3 x_1 x_2)))))

def gl_implication6888 {α : Type u} (u_1 : GLSet α) (u_2 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (x_1 = u_2)))

def gl_implication6889 {α : Type u} (u_1 : α) (u_2 : GLSet α) : Prop :=
  (∀ (x_1 : α), ((x_1 = u_1) → (u_2 x_1)))

def gl_implication6891 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) : Prop :=
  ((¬ (u_1 = u_2)) → (u_3 u_1))

def gl_implication69 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLSet α) : Prop :=
  (∀ (x_1 : α), ((u_2 x_1 u_1) → (¬ (u_3 x_1))))

def gl_implication6930 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) : Prop :=
  ((¬ (u_1 = u_2)) → (u_1 = u_3))

def gl_implication7 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((u_2 x_1 x_2) → (∀ (x_3 : α), ((u_2 x_1 x_3) → (x_2 = x_3)))))))

def gl_implication75 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → (u_2 x_1 x_2)))

def gl_implication8076 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLBinaryRelation α) (u_3 : α) (u_4 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → (∀ (x_3 : α), ((u_2 x_1 x_3) → (∀ (x_4 : α), ((u_2 x_2 x_4) → (u_4 u_3 x_3 x_4)))))))

def gl_implication9 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (¬ (u_3 x_1 u_2))))

def gl_inSequence {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (u_3 x_1 u_2)))))

def gl_mac {α : Type u} (u_1 : GLTernaryRelation α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_4 u_5 x_1) → (¬ (u_1 u_3 x_1 u_6)))))

def gl_or0 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) : Prop :=
  ((u_1 = u_2) ∨ (¬ (u_3 = u_4)))

def gl_or11 {α : Type u} (u_1 : α) (u_2 : GLSet α) (u_3 : α) : Prop :=
  ((u_2 u_1) ∨ (u_1 = u_3))

def gl_or14 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) : Prop :=
  ((u_1 = u_2) ∨ (u_1 = u_3))

def gl_or2 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) : Prop :=
  ((u_1 = u_2) ∨ (¬ (u_3 = u_2)))

def gl_preorder {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (u_2 u_3 x_1 u_4)))))

def gl_subset {α : Type u} (u_1 : GLSet α) (u_2 : GLSet α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (u_2 x_1)))

def gl_EnumerationRelationSet1 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLBinaryRelation α) : Prop :=
  (((gl_implication6884 u_3 u_1) ∧ (gl_implication6885 u_3 u_2)) ∧ (gl_implication6886 u_1 u_2 u_3))

def gl_EnumerationSet1 {α : Type u} (u_1 : α) (u_2 : GLSet α) : Prop :=
  ((gl_implication6888 u_2 u_1) ∧ (gl_implication6889 u_1 u_2))

def gl_and0 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : α) (u_5 : α) (u_6 : GLSet α) (u_7 : GLBinaryRelation α) (u_8 : GLTernaryRelation α) : Prop :=
  (((gl_implication58 u_1 u_2 u_3) ∧ (u_3 u_4 u_5)) ∧ (gl_implication59 u_6 u_7 u_3 u_2 u_8))

def gl_and12 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∧ (gl_preorder u_1 u_2 u_4 u_5))

def gl_and22 {α : Type u} (u_1 : α) (u_2 : GLSet α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) : Prop :=
  ((u_2 u_1) ∧ (gl_preorder u_3 u_4 u_1 u_5))

def gl_and27 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : GLTernaryRelation α) : Prop :=
  (((gl_preorder u_1 u_2 u_3 u_4) ∧ (gl_preorder u_1 u_2 u_4 u_5)) ∧ (gl_preorder u_1 u_6 u_4 u_5))

def gl_andGate {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((((gl_and31 u_3 u_1 u_4 u_5) ∨ (gl_and32 u_3 u_1 u_4 u_2 u_5)) ∨ (gl_and32 u_4 u_1 u_3 u_2 u_5)) ∨ (gl_and31 u_3 u_2 u_4 u_5))

def gl_existence12 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLTernaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_and24 u_2 u_3 u_4 u_5 u_6 u_7 x_1 u_8 u_9)))))

def gl_existence35 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_3 u_1 u_2 x_1) → (¬ (gl_mac u_3 u_4 u_5 u_6 u_7 x_1)))))

def gl_existence37 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : α) (u_5 : GLTernaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_existence36 u_1 u_3 x_1 u_4 u_5)))))

def gl_identity {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) : Prop :=
  (((gl_implication0 u_2 u_1) ∧ (gl_implication30 u_2)) ∧ (gl_implication31 u_1 u_2))

def gl_implication18 {α : Type u} (u_1 : GLSet α) (u_2 : GLSet α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((u_2 x_2) → (gl_existence1 u_3 x_1 x_2 u_4)))))

def gl_implication39 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : α) (u_4 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → ((u_4 u_2 x_1 u_3) → (gl_preorder u_1 u_4 u_2 u_3))))

def gl_implication4 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → ((u_3 u_2 x_1) → (gl_existence0 u_1 u_2 u_3))))

def gl_implication41 {α : Type u} (u_1 : GLSet α) (u_2 : GLSet α) (u_3 : GLTernaryRelation α) (u_4 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (gl_preorder u_2 u_3 u_4 x_1)))

def gl_implication42 {α : Type u} (u_1 : GLSet α) (u_2 : GLSet α) (u_3 : GLTernaryRelation α) (u_4 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (gl_preorder u_2 u_3 x_1 u_4)))

def gl_implication43 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLSet α) : Prop :=
  (∀ (x_1 : α), ((gl_preorder u_1 u_2 u_3 x_1) → ((gl_preorder u_1 u_2 x_1 u_4) → (u_5 x_1))))

def gl_implication5099 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLBinaryRelation α) : Prop :=
  ((¬ (u_1 = u_2)) → (gl_inSequence u_3 u_2 u_4))

def gl_implication5100 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : α) : Prop :=
  ((¬ (gl_inSequence u_1 u_2 u_3)) → (u_4 = u_2))

def gl_implication5240 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (gl_preorder u_1 u_2 u_3 u_4)) → (u_4 = u_5))

def gl_implication5241 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) : Prop :=
  ((¬ (u_1 = u_2)) → (gl_preorder u_3 u_4 u_5 u_1))

def gl_implication6 {α : Type u} (u_1 : GLSet α) (u_2 : GLSet α) (u_3 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (gl_existence0 u_2 x_1 u_3)))

def gl_implication6893 {α : Type u} (u_1 : GLSet α) (u_2 : GLSet α) (u_3 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (gl_or11 x_1 u_2 u_3)))

def gl_implication6894 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLSet α) : Prop :=
  (∀ (x_1 : α), ((gl_or11 x_1 u_1 u_2) → (u_3 x_1)))

def gl_implication6897 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) : Prop :=
  ((¬ (gl_and23 u_1 u_2 u_3 u_4)) → (u_5 u_1 u_3))

def gl_implication6898 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (u_3 u_1 u_2)) → (gl_and23 u_1 u_4 u_2 u_5))

def gl_implication6922 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) (u_6 : GLSet α) : Prop :=
  (∀ (x_1 : α), ((gl_preorder u_1 u_2 u_3 x_1) → ((gl_preorder u_1 u_2 x_1 u_4) → ((gl_preorder u_1 u_5 x_1 u_4) → (u_6 x_1)))))

def gl_implication6931 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → ((gl_preorder u_1 u_2 x_1 u_3) → (gl_or14 x_1 u_4 u_3))))

def gl_implication70 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → ((u_3 x_1 u_2) → (gl_inSequence u_1 u_2 u_3))))

def gl_implication7157 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) : Prop :=
  ((¬ (u_1 = u_2)) → (gl_preorder u_3 u_4 u_5 u_2))

def gl_implication7158 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (gl_preorder u_1 u_2 u_3 u_4)) → (u_5 = u_4))

def gl_implication7162 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) : Prop :=
  ((u_1 = u_2) → (gl_preorder u_3 u_4 u_1 u_2))

def gl_implication7163 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) : Prop :=
  ((¬ (gl_preorder u_1 u_2 u_3 u_4)) → (¬ (u_3 = u_4)))

def gl_implication7217 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) : Prop :=
  ((u_1 = u_2) → (gl_preorder u_3 u_4 u_5 u_2))

def gl_implication7218 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (gl_preorder u_1 u_2 u_3 u_4)) → (¬ (u_5 = u_4)))

def gl_implication7236 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) : Prop :=
  ((u_1 = u_2) → (gl_preorder u_3 u_4 u_1 u_5))

def gl_implication7238 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) : Prop :=
  ((u_1 = u_2) → (gl_preorder u_3 u_4 u_2 u_5))

def gl_implication7239 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (gl_preorder u_1 u_2 u_3 u_4)) → (¬ (u_5 = u_3)))

def gl_implication7328 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((¬ (gl_preorder u_1 u_2 u_3 u_4)) → (gl_preorder u_1 u_2 u_5 u_6))

def gl_implication7339 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (gl_preorder u_1 u_2 u_3 u_4)) → (u_3 = u_5))

def gl_implication7340 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) : Prop :=
  ((¬ (u_1 = u_2)) → (gl_preorder u_3 u_4 u_1 u_5))

def gl_implication74 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLSet α) (u_3 : GLTernaryRelation α) (u_4 : α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → (gl_preorder u_2 u_3 x_1 u_4)))

def gl_implication7524 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) : Prop :=
  ((¬ (gl_preorder u_1 u_2 u_3 u_4)) → (gl_preorder u_1 u_2 u_4 u_3))

def gl_implication76 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : GLBinaryRelation α) (u_5 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((gl_preorder u_1 u_2 x_1 u_3) → (∀ (x_2 : α), ((u_4 x_1 x_2) → (u_5 x_1 x_2)))))

def gl_implication7769 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLBinaryRelation α) : Prop :=
  ((gl_implication75 u_1 u_2) → ((gl_implication75 u_2 u_1) → (u_1 = u_2)))

def gl_implication7770 {α : Type u} (u_1 : GLSet α) (u_2 : GLSet α) : Prop :=
  ((gl_subset u_1 u_2) → ((gl_subset u_2 u_1) → (u_1 = u_2)))

def gl_implication79 {α : Type u} (u_1 : GLSet α) (u_2 : GLSet α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : GLSet α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → ((gl_preorder u_2 u_3 x_1 u_4) → (u_5 x_1))))

def gl_implication7964 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLTernaryRelation α) : Prop :=
  ((u_4 u_1 u_2 u_3) → ((u_7 u_5 u_3 u_6) → (gl_mac u_7 u_4 u_5 u_1 u_2 u_6)))

def gl_implication8027 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (gl_and31 u_1 u_2 u_3 u_4)) → ((¬ (gl_and32 u_3 u_2 u_1 u_5 u_4)) → ((¬ (gl_and31 u_1 u_5 u_3 u_4)) → (gl_and32 u_1 u_2 u_3 u_5 u_4))))

def gl_implication8028 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (gl_and31 u_1 u_2 u_3 u_4)) → ((¬ (gl_and32 u_1 u_2 u_3 u_5 u_4)) → ((¬ (gl_and31 u_1 u_5 u_3 u_4)) → (gl_and32 u_3 u_2 u_1 u_5 u_4))))

def gl_implication8029 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (gl_and31 u_1 u_2 u_3 u_4)) → ((¬ (gl_and32 u_1 u_2 u_3 u_5 u_4)) → ((¬ (gl_and32 u_3 u_2 u_1 u_5 u_4)) → (gl_and31 u_1 u_5 u_3 u_4))))

def gl_implication8030 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (gl_and32 u_1 u_2 u_3 u_4 u_5)) → ((¬ (gl_and32 u_3 u_2 u_1 u_4 u_5)) → ((¬ (gl_and32 u_3 u_2 u_5 u_4 u_1)) → (gl_and31 u_3 u_4 u_1 u_5))))

def gl_implication8031 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (gl_and31 u_1 u_2 u_3 u_4)) → ((¬ (gl_and32 u_1 u_5 u_3 u_2 u_4)) → ((¬ (gl_and32 u_1 u_5 u_4 u_2 u_3)) → (gl_and32 u_3 u_5 u_1 u_2 u_4))))

def gl_implication8032 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (gl_and31 u_1 u_2 u_3 u_4)) → ((¬ (gl_and32 u_3 u_5 u_1 u_2 u_4)) → ((¬ (gl_and32 u_1 u_5 u_4 u_2 u_3)) → (gl_and32 u_1 u_5 u_3 u_2 u_4))))

def gl_implication8033 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (gl_and31 u_1 u_2 u_3 u_4)) → ((¬ (gl_and32 u_3 u_5 u_1 u_2 u_4)) → ((¬ (gl_and32 u_1 u_5 u_3 u_2 u_4)) → (gl_and32 u_1 u_5 u_4 u_2 u_3))))

def gl_implication8143 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (gl_and31 u_1 u_2 u_3 u_4)) → (gl_and31 u_1 u_5 u_3 u_4))

def gl_or12 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : α) (u_5 : α) : Prop :=
  ((u_3 u_1 u_2) ∨ (gl_and23 u_1 u_4 u_2 u_5))

def gl_or15 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (u_5 = u_4))

def gl_or16 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (¬ (u_3 = u_4)))

def gl_or21 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (¬ (u_5 = u_4)))

def gl_or22 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) (u_6 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (gl_preorder u_1 u_5 u_6 u_4))

def gl_or23 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (¬ (u_3 = u_5)))

def gl_or24 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (¬ (u_5 = u_3)))

def gl_or25 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (¬ (u_4 = u_5)))

def gl_or26 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (gl_preorder u_1 u_2 u_5 u_6))

def gl_or28 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (gl_preorder u_1 u_2 u_5 u_3))

def gl_or29 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (gl_preorder u_1 u_5 u_6 u_7))

def gl_or3 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : α) : Prop :=
  ((gl_inSequence u_1 u_2 u_3) ∨ (u_4 = u_2))

def gl_or30 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) (u_6 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (gl_preorder u_1 u_5 u_6 u_3))

def gl_or32 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (gl_preorder u_1 u_2 u_5 u_4))

def gl_or33 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) : Prop :=
  ((u_1 = u_2) ∨ (gl_preorder u_3 u_4 u_1 u_5))

def gl_or35 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (gl_preorder u_1 u_2 u_4 u_3))

def gl_or45 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (gl_preorder u_1 u_2 u_3 u_5))

def gl_or48 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  (((gl_and31 u_1 u_2 u_3 u_4) ∨ (gl_and32 u_1 u_2 u_3 u_5 u_4)) ∨ (gl_and31 u_1 u_5 u_3 u_4))

def gl_or56 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((gl_and31 u_1 u_2 u_3 u_4) ∨ (gl_and31 u_1 u_5 u_3 u_4))

def gl_or62 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : α) : Prop :=
  ((((((((gl_and34 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8) ∨ (gl_and35 u_1 u_2 u_3 u_4 u_5 u_9 u_6 u_7 u_8)) ∨ (gl_and36 u_1 u_2 u_3 u_9 u_4 u_5 u_6 u_7 u_8)) ∨ (gl_and37 u_1 u_2 u_3 u_9 u_4 u_5 u_6 u_7 u_8)) ∨ (gl_and37 u_1 u_9 u_3 u_2 u_6 u_4 u_5 u_7 u_8)) ∨ (gl_and37 u_1 u_9 u_3 u_2 u_5 u_4 u_6 u_7 u_8)) ∨ (gl_and37 u_5 u_2 u_1 u_9 u_7 u_3 u_4 u_6 u_8)) ∨ (gl_and37 u_6 u_2 u_1 u_9 u_7 u_3 u_4 u_5 u_8))

def gl_or63 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((((gl_and38 u_1 u_2 u_3 u_4 u_5) ∨ (gl_and39 u_1 u_2 u_3 u_6 u_4 u_5)) ∨ (gl_and39 u_1 u_6 u_3 u_2 u_5 u_4)) ∨ (gl_and38 u_1 u_6 u_3 u_4 u_5))

def gl_or64 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((((gl_and38 u_1 u_2 u_3 u_4 u_5) ∨ (gl_and39 u_1 u_2 u_3 u_6 u_4 u_5)) ∨ (gl_and39 u_1 u_6 u_3 u_2 u_5 u_4)) ∨ (gl_and40 u_1 u_6 u_3 u_4 u_5 u_2))

def gl_or65 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  ((((((((gl_and41 u_1 u_2 u_3 u_4 u_5 u_6 u_7) ∨ (gl_and42 u_1 u_2 u_3 u_4 u_5 u_6 u_8 u_7)) ∨ (gl_and43 u_1 u_2 u_3 u_8 u_4 u_5 u_6 u_7)) ∨ (gl_and43 u_3 u_8 u_1 u_2 u_5 u_4 u_6 u_7)) ∨ (gl_and43 u_3 u_2 u_1 u_8 u_4 u_5 u_6 u_7)) ∨ (gl_and43 u_1 u_8 u_3 u_2 u_5 u_4 u_6 u_7)) ∨ (gl_and44 u_1 u_8 u_3 u_4 u_5 u_2 u_6 u_7)) ∨ (gl_and43 u_1 u_8 u_5 u_2 u_3 u_7 u_4 u_6))

def gl_or7 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (¬ (u_5 = u_6)))

def gl_or8 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) : Prop :=
  ((u_1 = u_2) ∨ (gl_preorder u_3 u_4 u_5 u_6))

def gl_or9 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) : Prop :=
  ((u_1 = u_2) ∨ (gl_preorder u_3 u_4 u_5 u_1))

def gl_orGate {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((((gl_and31 u_3 u_1 u_4 u_5) ∨ (gl_and32 u_4 u_2 u_3 u_1 u_5)) ∨ (gl_and32 u_3 u_2 u_4 u_1 u_5)) ∨ (gl_and31 u_3 u_2 u_4 u_5))

def gl_ordered {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_3 x_1 x_2) → (∀ (x_3 : α) (x_4 : α), ((u_3 x_3 x_4) → ((gl_preorder u_1 u_2 x_1 x_3) → (gl_preorder u_1 u_2 x_4 x_2))))))

def gl_strictOrder {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∧ (¬ (u_3 = u_4)))

def gl_xorGate {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((((gl_and31 u_3 u_1 u_4 u_5) ∨ (gl_and32 u_4 u_2 u_3 u_1 u_5)) ∨ (gl_and32 u_3 u_2 u_4 u_1 u_5)) ∨ (gl_and32 u_3 u_2 u_5 u_1 u_4))

def gl_addToSet {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLSet α) : Prop :=
  ((gl_implication6893 u_3 u_1 u_2) ∧ (gl_implication6894 u_1 u_2 u_3))

def gl_adderEq {α : Type u} (u_1 : GLTernaryRelation α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 u_3 u_4 x_1) → (¬ (gl_existence35 x_1 u_5 u_1 u_2 u_6 u_7 u_8)))))

def gl_and26 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLTernaryRelation α) (u_8 : GLSet α) : Prop :=
  (((u_4 u_1 u_2 u_3) ∧ (u_7 u_3 u_5 u_6)) ∧ (gl_strictOrder u_8 u_7 u_5 u_2))

def gl_and33 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  ((gl_xorGate u_1 u_2 u_3 u_4 u_5) ∧ (gl_orGate u_1 u_2 u_6 u_7 u_8))

def gl_bezEq {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_existence12 u_1 u_5 u_6 x_1 u_3 u_7 u_8 u_4 u_2)))))

def gl_divisorSet {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : GLSet α) : Prop :=
  ((((gl_implication41 u_6 u_1 u_2 u_4) ∧ (gl_implication42 u_6 u_1 u_2 u_5)) ∧ (gl_implication42 u_6 u_1 u_3 u_5)) ∧ (gl_implication6922 u_1 u_2 u_4 u_5 u_3 u_6))

def gl_existence22 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_EnumerationRelationSet1 u_1 u_2 x_1) → (¬ (gl_inSequence u_3 u_4 x_1)))))

def gl_existence23 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_EnumerationRelationSet1 u_1 u_2 x_1) → (¬ (x_1 = u_3)))))

def gl_existence24 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_EnumerationRelationSet1 u_1 u_2 x_1) → (¬ (u_3 = x_1)))))

def gl_existence25 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_EnumerationRelationSet1 u_1 u_2 x_1) → (¬ (gl_ordered u_3 u_4 x_1)))))

def gl_fXY {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLSet α) (u_3 : GLSet α) : Prop :=
  ((((gl_implication0 u_1 u_2) ∧ (gl_implication1 u_1 u_3)) ∧ (gl_implication6 u_2 u_3 u_1)) ∧ (gl_implication7 u_2 u_1))

def gl_fXYZ {α : Type u} (u_1 : GLTernaryRelation α) (u_2 : GLSet α) (u_3 : GLSet α) (u_4 : GLSet α) : Prop :=
  (((((gl_implication11 u_1 u_2) ∧ (gl_implication12 u_1 u_3)) ∧ (gl_implication13 u_1 u_4)) ∧ (gl_implication18 u_2 u_3 u_4 u_1)) ∧ (gl_implication19 u_2 u_3 u_1))

def gl_implication198 {α : Type u} (u_1 : GLSet α) (u_2 : GLSet α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (gl_and22 x_1 u_2 u_3 u_4 u_5)))

def gl_implication60 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : α) (u_5 : α) (u_6 : GLSet α) (u_7 : GLBinaryRelation α) (u_8 : GLTernaryRelation α) : Prop :=
  ((gl_implication58 u_1 u_2 u_3) → ((u_3 u_4 u_5) → ((gl_implication59 u_6 u_7 u_3 u_2 u_8) → (gl_and0 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8))))

def gl_implication6109 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) → ((¬ (u_3 = u_4)) → (gl_strictOrder u_1 u_2 u_3 u_4)))

def gl_implication6110 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : α) (u_4 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → ((u_4 u_2 x_1 u_3) → ((¬ (u_2 = u_3)) → (gl_strictOrder u_1 u_4 u_2 u_3)))))

def gl_implication6899 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLBinaryRelation α) (u_3 : α) (u_4 : α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → (gl_or12 x_1 x_2 u_2 u_3 u_4)))

def gl_implication6900 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : α) (u_3 : α) (u_4 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((gl_or12 x_1 x_2 u_1 u_2 u_3) → (u_4 x_1 x_2)))

def gl_implication7164 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) : Prop :=
  ((¬ (gl_strictOrder u_1 u_2 u_3 u_4)) → (u_4 = u_3))

def gl_implication7165 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) : Prop :=
  ((¬ (u_1 = u_2)) → (gl_strictOrder u_3 u_4 u_2 u_1))

def gl_implication7166 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) : Prop :=
  ((¬ (gl_strictOrder u_1 u_2 u_3 u_4)) → (u_3 = u_4))

def gl_implication7167 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) : Prop :=
  ((¬ (u_1 = u_2)) → (gl_strictOrder u_3 u_4 u_1 u_2))

def gl_implication7170 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) : Prop :=
  ((¬ (gl_strictOrder u_1 u_2 u_3 u_4)) → (gl_preorder u_1 u_2 u_4 u_3))

def gl_implication7699 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((¬ (gl_preorder u_1 u_2 u_3 u_4)) → (gl_strictOrder u_1 u_2 u_5 u_6))

def gl_implication7980 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : α) (u_5 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_2 u_1 x_1) → (∀ (x_2 : α), ((u_3 u_1 x_2) → ((u_5 x_1 x_2 u_4) → (gl_existence37 u_1 u_2 u_3 u_4 u_5))))))

def gl_implication7981 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → (gl_existence37 x_1 u_2 u_3 x_2 u_4)))

def gl_implication8155 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (gl_and32 u_1 u_2 u_3 u_4 u_5)) → (gl_or48 u_3 u_2 u_1 u_5 u_4))

def gl_implication8170 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (gl_and32 u_1 u_2 u_3 u_4 u_5)) → (gl_or56 u_1 u_2 u_3 u_5 u_4))

def gl_interval {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLSet α) : Prop :=
  (((((gl_implication41 u_5 u_1 u_2 u_3) ∧ (gl_implication42 u_5 u_1 u_2 u_4)) ∧ (gl_implication43 u_1 u_2 u_3 u_4 u_5)) ∧ (u_1 u_3)) ∧ (u_1 u_4))

def gl_limitSequence {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : GLBinaryRelation α) (u_5 : GLBinaryRelation α) : Prop :=
  (((gl_implication74 u_5 u_1 u_2 u_3) ∧ (gl_implication75 u_5 u_4)) ∧ (gl_implication76 u_1 u_2 u_3 u_4 u_5))

def gl_limitSet {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLSet α) (u_4 : α) (u_5 : GLSet α) : Prop :=
  (((gl_subset u_5 u_3) ∧ (gl_implication42 u_5 u_1 u_2 u_4)) ∧ (gl_implication79 u_3 u_1 u_2 u_4 u_5))

def gl_minimum {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLSet α) (u_4 : α) : Prop :=
  ((u_3 u_4) ∧ (gl_implication41 u_3 u_1 u_2 u_4))

def gl_or17 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) : Prop :=
  ((u_1 = u_2) ∨ (gl_strictOrder u_3 u_4 u_2 u_1))

def gl_or18 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) : Prop :=
  ((u_1 = u_2) ∨ (gl_strictOrder u_3 u_4 u_1 u_2))

def gl_or20 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (gl_strictOrder u_1 u_2 u_4 u_3))

def gl_or27 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (gl_strictOrder u_1 u_2 u_4 u_5))

def gl_or31 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) (u_6 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (gl_strictOrder u_1 u_5 u_6 u_3))

def gl_or37 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (gl_strictOrder u_1 u_5 u_4 u_3))

def gl_or38 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((gl_strictOrder u_1 u_2 u_3 u_4) ∨ (gl_preorder u_1 u_2 u_4 u_5))

def gl_or39 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (gl_strictOrder u_1 u_5 u_3 u_4))

def gl_or40 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((gl_strictOrder u_1 u_2 u_3 u_4) ∨ (gl_preorder u_1 u_2 u_5 u_6))

def gl_or41 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) : Prop :=
  (((gl_strictOrder u_1 u_2 u_3 u_4) ∨ (u_3 = u_4)) ∨ (gl_strictOrder u_1 u_2 u_4 u_3))

def gl_or43 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) (u_6 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (gl_strictOrder u_1 u_5 u_6 u_4))

def gl_prime {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_5 u_6) ∧ (gl_implication6931 u_1 u_3 u_6 u_4))

def gl_NaturalNumbers {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : GLTernaryRelation α) : Prop :=
  ((((((((((((((u_1 u_2) ∧ (gl_fXY u_3 u_1 u_1)) ∧ (gl_implication9 u_1 u_2 u_3)) ∧ (gl_implication10 u_1 u_3)) ∧ (gl_fXYZ u_4 u_1 u_1 u_1)) ∧ (gl_implication21 u_1 u_2 u_4)) ∧ (gl_implication22 u_1 u_2 u_4)) ∧ (gl_implication23 u_1 u_3 u_4)) ∧ (gl_implication24 u_1 u_3 u_4)) ∧ (gl_fXYZ u_5 u_1 u_1 u_1)) ∧ (gl_implication25 u_1 u_2 u_5)) ∧ (gl_implication26 u_2 u_1 u_5)) ∧ (gl_implication27 u_1 u_3 u_5 u_4)) ∧ (gl_implication28 u_1 u_3 u_5 u_4))

def gl_appendToSequence {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLBinaryRelation α) : Prop :=
  ((gl_implication6899 u_4 u_3 u_1 u_2) ∧ (gl_implication6900 u_3 u_1 u_2 u_4))

def gl_existence10 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLSet α) (u_4 : α) (u_5 : α) : Prop :=
  (¬ (∀ (x_1 : GLSet α), ((gl_limitSet u_1 u_2 u_3 u_4 x_1) → (¬ (¬ (gl_interval u_1 u_2 u_4 u_5 x_1))))))

def gl_existence15 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLTernaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_and26 u_2 u_3 x_1 u_4 u_5 u_6 u_7 u_1)))))

def gl_existence16 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : GLSet α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_3 u_1 u_2 x_1) → (¬ (gl_bezEq u_4 u_3 u_5 u_6 u_7 u_8 u_9 x_1)))))

def gl_existence17 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : GLSet α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_3 u_1 u_2 x_1) → (¬ (gl_bezEq u_4 u_3 u_5 u_6 u_7 x_1 u_8 u_9)))))

def gl_existence2 {α : Type u} (u_1 : GLSet α) (u_2 : GLSet α) (u_3 : α) (u_4 : GLBinaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLTernaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_fXY x_1 u_1 u_2) → (¬ (gl_and0 u_3 u_4 x_1 u_5 u_6 u_1 u_7 u_8)))))

def gl_existence26 {α : Type u} (u_1 : α) (u_2 : GLSet α) (u_3 : GLTernaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLSet α), ((gl_EnumerationSet1 u_1 x_1) → (¬ (gl_interval u_2 u_3 u_1 u_1 x_1)))))

def gl_existence28 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) : Prop :=
  (¬ (∀ (x_1 : GLSet α), ((gl_addToSet u_1 u_2 x_1) → (¬ (gl_interval u_3 u_4 u_5 u_2 x_1)))))

def gl_existence38 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_adderEq u_3 u_4 u_5 u_6 u_7 u_8 x_1 u_9)))))

def gl_existence44 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_andGate u_1 u_2 u_3 u_4 x_1) → (¬ (gl_and33 u_1 u_2 u_3 u_4 u_5 u_6 x_1 u_7)))))

def gl_existence7 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLSet α) (u_4 : α) (u_5 : α) : Prop :=
  (¬ (∀ (x_1 : GLSet α), ((gl_limitSet u_1 u_2 u_3 u_4 x_1) → (¬ (gl_interval u_1 u_2 u_5 u_4 x_1)))))

def gl_existence8 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLSet α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (¬ (∀ (x_1 : GLSet α), ((gl_limitSet u_1 u_2 u_3 u_4 x_1) → (¬ (¬ (gl_interval u_1 u_2 u_5 u_6 x_1))))))

def gl_existence9 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLSet α) (u_4 : α) (u_5 : α) : Prop :=
  (¬ (∀ (x_1 : GLSet α), ((gl_limitSet u_1 u_2 u_3 u_4 x_1) → (¬ (¬ (gl_interval u_1 u_2 u_5 u_4 x_1))))))

def gl_hasMinimum {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLSet α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_minimum u_1 u_2 u_3 x_1)))))

def gl_implication44 {α : Type u} (u_1 : GLSet α) (u_2 : GLSet α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) : Prop :=
  ((gl_implication41 u_1 u_2 u_3 u_4) → ((gl_implication42 u_1 u_2 u_3 u_5) → ((gl_implication43 u_2 u_3 u_4 u_5 u_1) → ((u_2 u_4) → ((u_2 u_5) → (gl_interval u_2 u_3 u_4 u_5 u_1))))))

def gl_implication6921 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((u_1 x_2) → (∀ (x_3 : α), ((u_3 u_2 x_3 x_1) → (∀ (x_4 : α), ((u_3 u_4 x_4 x_2) → ((u_6 x_2 u_5 x_1) → (gl_bezEq u_1 u_6 u_3 u_5 u_2 x_3 u_4 x_4))))))))))

def gl_implication6924 {α : Type u} (u_1 : α) (u_2 : GLSet α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) : Prop :=
  ((u_2 u_1) → ((gl_implication41 u_2 u_3 u_4 u_1) → (gl_minimum u_3 u_4 u_2 u_1)))

def gl_implication6926 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLSet α) : Prop :=
  (∀ (x_1 : α), ((gl_minimum u_1 u_2 u_3 x_1) → (¬ (u_1 x_1))))

def gl_implication7972 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  (∀ (x_1 : α), ((u_3 u_1 u_2 x_1) → (∀ (x_2 : α), ((u_3 x_1 u_4 x_2) → ((gl_mac u_3 u_5 u_6 u_7 u_8 x_2) → (gl_adderEq u_3 u_5 u_1 u_2 u_4 u_6 u_7 u_8))))))

def gl_implication7973 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLTernaryRelation α) (u_8 : α) : Prop :=
  (∀ (x_1 : α), ((u_3 u_1 u_2 x_1) → (∀ (x_2 : α), ((u_3 x_1 u_4 x_2) → (∀ (x_3 : α), ((u_7 u_5 u_6 x_3) → ((u_3 u_8 x_3 x_2) → (gl_adderEq u_3 u_7 u_1 u_2 u_4 u_8 u_5 u_6))))))))

def gl_implication8 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLSet α) (u_3 : GLSet α) : Prop :=
  ((gl_implication0 u_1 u_2) → ((gl_implication1 u_1 u_3) → ((gl_implication6 u_2 u_3 u_1) → ((gl_implication7 u_2 u_1) → (gl_fXY u_1 u_2 u_3)))))

def gl_or13 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  ((gl_bezEq u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8) ∨ (gl_bezEq u_1 u_2 u_3 u_4 u_7 u_8 u_5 u_6))

def gl_primeseq {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_6 x_1 x_2) → (gl_prime u_1 u_2 u_3 u_4 u_5 x_2)))

def gl_sequence {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLSet α), ((gl_interval u_1 u_2 u_3 u_4 x_1) → (¬ (gl_fXY u_5 x_1 u_1)))))

def gl_AnchorFTA {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : GLBinaryRelation α) : Prop :=
  ((((gl_NaturalNumbers u_1 u_2 u_3 u_4 u_5) ∧ (u_3 u_2 u_6)) ∧ (u_3 u_6 u_7)) ∧ (gl_identity u_1 u_8))

def gl_AnchorGauss {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : GLBinaryRelation α) : Prop :=
  ((((gl_NaturalNumbers u_1 u_2 u_3 u_4 u_5) ∧ (u_3 u_2 u_6)) ∧ (u_3 u_6 u_7)) ∧ (gl_identity u_1 u_8))

def gl_AnchorPeano {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : α) : Prop :=
  ((gl_NaturalNumbers u_1 u_2 u_3 u_4 u_5) ∧ (u_3 u_2 u_6))

def gl_existence11 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : GLBinaryRelation α) (u_5 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_limitSequence u_1 u_2 u_3 u_4 x_1) → (¬ (gl_sequence u_1 u_2 u_5 u_3 x_1)))))

def gl_existence13 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_or13 u_1 u_2 u_3 u_4 u_5 u_6 u_7 x_1)))))

def gl_existence19 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_EnumerationRelationSet1 u_1 u_2 x_1) → (¬ (gl_primeseq u_3 u_4 u_5 u_6 u_7 x_1)))))

def gl_existence20 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_appendToSequence u_1 u_2 u_3 x_1) → (¬ (x_1 = u_4)))))

def gl_existence21 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_appendToSequence u_1 u_2 u_3 x_1) → (¬ (u_4 = x_1)))))

def gl_existence27 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_EnumerationRelationSet1 u_1 u_2 x_1) → (¬ (gl_sequence u_3 u_4 u_1 u_1 x_1)))))

def gl_existence29 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLSet α) (u_5 : GLTernaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_appendToSequence u_1 u_2 u_3 x_1) → (¬ (gl_ordered u_4 u_5 x_1)))))

def gl_existence31 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : GLBinaryRelation α) (u_5 : α) (u_6 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_limitSequence u_1 u_2 u_3 u_4 x_1) → (¬ (gl_appendToSequence u_5 u_6 x_1 u_4)))))

def gl_existence32 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) : Prop :=
  (¬ (∀ (x_1 : GLSet α), ((gl_divisorSet u_1 u_2 u_3 u_4 u_5 x_1) → (¬ (gl_hasMinimum u_1 u_2 x_1)))))

def gl_existence33 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLSet α) (u_5 : GLTernaryRelation α) (u_6 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_appendToSequence u_1 u_2 u_3 x_1) → (¬ (gl_sequence u_4 u_5 u_6 u_1 x_1)))))

def gl_existence39 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : α) (u_4 : GLTernaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_existence38 u_3 u_2 u_4 u_5 u_6 u_7 x_1 u_8 u_9)))))

def gl_existence45 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_andGate u_1 u_2 u_3 u_4 x_1) → (¬ (gl_existence44 u_1 u_2 u_5 u_6 u_7 x_1 u_8)))))

def gl_fold {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : GLBinaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  (¬ (∀ (x_1 : GLSet α), ((gl_interval u_1 u_3 u_6 u_7 x_1) → (¬ (gl_existence2 x_1 u_1 u_6 u_5 u_7 u_8 u_2 u_4)))))

def gl_implication47 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : GLSet α), ((gl_interval u_1 u_2 u_3 u_4 x_1) → ((gl_fXY u_5 x_1 u_1) → (gl_sequence u_1 u_2 u_3 u_4 u_5))))

def gl_implication49 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : GLSet α), ((gl_interval u_1 u_2 u_3 u_4 x_1) → ((gl_implication0 u_5 x_1) → ((gl_implication1 u_5 u_1) → ((gl_implication6 x_1 u_1 u_5) → ((gl_implication7 x_1 u_5) → (gl_sequence u_1 u_2 u_3 u_4 u_5)))))))

def gl_implication62 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLSet α) (u_3 : GLSet α) (u_4 : α) (u_5 : GLBinaryRelation α) (u_6 : α) (u_7 : α) (u_8 : GLBinaryRelation α) (u_9 : GLTernaryRelation α) : Prop :=
  ((gl_fXY u_1 u_2 u_3) → ((gl_and0 u_4 u_5 u_1 u_6 u_7 u_2 u_8 u_9) → (gl_existence2 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9)))

def gl_implication6901 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLBinaryRelation α) (u_3 : α) (u_4 : α) : Prop :=
  ((gl_implication6899 u_1 u_2 u_3 u_4) → ((gl_implication6900 u_2 u_3 u_4 u_1) → (gl_appendToSequence u_3 u_4 u_2 u_1)))

def gl_implication6919 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((gl_bezEq u_1 u_2 u_3 u_4 u_5 x_1 u_6 x_2) → (gl_or13 u_1 u_2 u_3 u_4 u_5 x_1 u_6 x_2)))

def gl_implication6920 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((gl_bezEq u_1 u_2 u_3 u_4 u_5 x_1 u_6 x_2) → (gl_or13 u_1 u_2 u_3 u_4 u_6 x_2 u_5 x_1)))

def gl_implication7756 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : GLSet α) (u_5 : α) (u_6 : α) (u_7 : GLTernaryRelation α) (u_8 : α) (u_9 : α) : Prop :=
  (∀ (x_1 : α), ((u_3 u_1 u_2 x_1) → (∀ (x_2 : α), ((u_4 x_2) → (∀ (x_3 : α), ((u_4 x_3) → ((u_7 u_5 u_6 x_2) → ((u_7 u_8 x_1 x_3) → ((u_3 x_3 u_9 x_2) → (gl_existence16 u_1 u_2 u_3 u_4 u_7 u_9 u_5 u_6 u_8))))))))))

def gl_implication7761 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : GLSet α) (u_5 : α) (u_6 : GLTernaryRelation α) (u_7 : α) (u_8 : α) (u_9 : α) : Prop :=
  (∀ (x_1 : α), ((u_3 u_1 u_2 x_1) → (∀ (x_2 : α), ((u_4 x_2) → (∀ (x_3 : α), ((u_4 x_3) → ((u_6 u_5 x_1 x_2) → ((u_6 u_7 u_8 x_3) → ((u_3 x_3 u_9 x_2) → (gl_existence17 u_1 u_2 u_3 u_4 u_6 u_9 u_5 u_7 u_8))))))))))

def gl_implication7912 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLSet α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) → (gl_hasMinimum u_1 u_2 u_5))

def gl_implication8081 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_2 u_1 x_1) → (gl_sequence u_3 u_4 u_5 x_1 u_6)))

def gl_or44 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLSet α) (u_4 : α) (u_5 : α) : Prop :=
  ((gl_hasMinimum u_1 u_2 u_3) ∨ (¬ (gl_preorder u_1 u_2 u_4 u_5)))

def gl_pow2Seq {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLBinaryRelation α) : Prop :=
  (((gl_sequence u_1 u_3 u_5 u_8 u_9) ∧ (u_9 u_5 u_6)) ∧ (gl_implication8076 u_2 u_9 u_7 u_4))

def gl_remainder {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_existence15 u_1 x_1 u_5 u_3 u_6 u_4 u_2)))))

def gl_and30 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : GLSet α) (u_6 : GLBinaryRelation α) (u_7 : GLTernaryRelation α) (u_8 : α) (u_9 : α) (u_10 : α) : Prop :=
  ((gl_implication7981 u_1 u_2 u_3 u_4) ∧ (gl_fold u_5 u_6 u_7 u_7 u_1 u_8 u_9 u_10))

def gl_bez1 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_existence13 u_1 u_2 u_3 u_4 u_5 x_1 u_6)))))

def gl_existence18 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_remainder u_1 u_2 u_3 u_4 u_5 x_1)))))

def gl_existence30 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLBinaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : GLTernaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_EnumerationRelationSet1 u_1 u_2 x_1) → (¬ (gl_fold u_3 u_4 u_5 u_6 x_1 u_1 u_1 u_2)))))

def gl_existence34 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLSet α) (u_5 : GLBinaryRelation α) (u_6 : GLTernaryRelation α) (u_7 : GLTernaryRelation α) (u_8 : α) (u_9 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_appendToSequence u_1 u_2 u_3 x_1) → (¬ (gl_fold u_4 u_5 u_6 u_7 x_1 u_8 u_1 u_9)))))

def gl_existence40 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : α) (u_4 : GLBinaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : GLTernaryRelation α) (u_7 : α) (u_8 : α) (u_9 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_existence39 u_3 u_4 u_1 u_5 u_6 u_7 u_8 u_9 x_1)))))

def gl_existence46 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLBinaryRelation α) (u_5 : GLTernaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_EnumerationRelationSet1 u_1 u_2 x_1) → (¬ (gl_fold u_3 u_4 u_5 u_5 x_1 u_1 u_1 u_2)))))

def gl_existence47 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLSet α) (u_5 : GLBinaryRelation α) (u_6 : GLTernaryRelation α) (u_7 : α) (u_8 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_appendToSequence u_1 u_2 u_3 x_1) → (¬ (gl_fold u_4 u_5 u_6 u_6 x_1 u_7 u_1 u_8)))))

def gl_fullAdder {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_xorGate u_1 u_2 u_3 u_4 x_1) → (¬ (gl_existence45 u_1 u_2 u_3 u_4 x_1 u_5 u_6 u_7)))))

def gl_implication33 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : GLBinaryRelation α) : Prop :=
  ((gl_NaturalNumbers u_1 u_2 u_3 u_4 u_5) → ((u_3 u_2 u_6) → ((u_3 u_6 u_7) → ((gl_identity u_1 u_8) → (gl_AnchorGauss u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8)))))

def gl_implication36 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : α) : Prop :=
  ((gl_NaturalNumbers u_1 u_2 u_3 u_4 u_5) → ((u_3 u_2 u_6) → (gl_AnchorPeano u_1 u_2 u_3 u_4 u_5 u_6)))

def gl_implication66 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLSet α) (u_6 : GLBinaryRelation α) (u_7 : α) (u_8 : GLBinaryRelation α) (u_9 : GLTernaryRelation α) : Prop :=
  ((gl_interval u_1 u_2 u_3 u_4 u_5) → ((gl_existence2 u_5 u_1 u_3 u_6 u_4 u_7 u_8 u_9) → (gl_fold u_1 u_8 u_2 u_9 u_6 u_3 u_4 u_7)))

def gl_implication67 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : GLSet α), ((gl_interval u_1 u_2 u_3 u_4 x_1) → (∀ (x_2 : GLBinaryRelation α), ((gl_fXY x_2 x_1 u_1) → ((gl_implication58 u_3 u_5 x_2) → ((x_2 u_4 u_6) → ((gl_implication59 x_1 u_7 x_2 u_5 u_8) → (gl_fold u_1 u_7 u_2 u_8 u_5 u_3 u_4 u_6))))))))

def gl_primeFactorSeq {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLBinaryRelation α) (u_10 : α) : Prop :=
  ((((gl_sequence u_1 u_3 u_5 u_8 u_9) ∧ (gl_primeseq u_1 u_3 u_4 u_6 u_7 u_9)) ∧ (gl_ordered u_1 u_3 u_9)) ∧ (gl_fold u_1 u_2 u_3 u_4 u_9 u_5 u_8 u_10))

def gl_existence14 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) (u_6 : GLTernaryRelation α) (u_7 : α) (u_8 : α) (u_9 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_sequence u_1 u_2 u_3 u_4 x_1) → (¬ (gl_primeFactorSeq u_1 u_5 u_2 u_6 u_3 u_7 u_8 u_4 x_1 u_9)))))

def gl_existence41 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : α) (u_5 : GLBinaryRelation α) (u_6 : GLTernaryRelation α) (u_7 : GLTernaryRelation α) (u_8 : α) (u_9 : α) (u_10 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_existence40 x_1 u_3 u_4 u_5 u_6 u_7 u_8 u_9 u_10)))))

def gl_implication6918 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((u_1 x_2) → ((gl_or13 u_1 u_2 u_3 u_4 u_5 x_1 u_6 x_2) → (gl_bez1 u_1 u_2 u_3 u_4 u_5 u_6))))))

def gl_implication6934 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) (u_6 : GLTernaryRelation α) (u_7 : α) (u_8 : α) (u_9 : GLBinaryRelation α) (u_10 : α) : Prop :=
  ((gl_sequence u_1 u_2 u_3 u_4 u_5) → ((gl_primeseq u_1 u_2 u_6 u_7 u_8 u_5) → ((gl_ordered u_1 u_2 u_5) → ((gl_fold u_1 u_9 u_2 u_6 u_5 u_3 u_4 u_10) → (gl_primeFactorSeq u_1 u_9 u_2 u_6 u_3 u_7 u_8 u_4 u_5 u_10)))))

def gl_implication7766 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((u_1 x_2) → (∀ (x_3 : α), ((u_1 x_3) → ((u_3 x_2 u_2 x_3) → ((u_5 x_3 x_1 u_4) → ((gl_strictOrder u_1 u_5 x_1 u_2) → (gl_existence18 u_1 u_5 u_3 u_4 u_2))))))))))

def gl_implication7767 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((u_1 x_2) → (∀ (x_3 : α), ((u_1 x_3) → ((u_3 x_2 u_2 x_3) → ((u_5 x_3 x_1 u_4) → ((gl_preorder u_1 u_5 x_1 u_2) → ((¬ (x_1 = u_2)) → (gl_existence18 u_1 u_5 u_3 u_4 u_2)))))))))))

def gl_implication8082 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : GLBinaryRelation α) (u_5 : GLBinaryRelation α) (u_6 : α) (u_7 : α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → (∀ (x_3 : α), ((u_2 x_1 x_3) → (∀ (x_4 : α), ((u_3 x_1 x_4) → (∀ (x_5 : α), ((u_4 x_1 x_5) → (∀ (x_6 : α), ((u_5 x_1 x_6) → (∀ (x_7 : α), ((u_3 x_6 x_7) → (gl_fullAdder u_6 u_7 x_2 x_3 x_4 x_5 x_7)))))))))))))

def gl_placeVal {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_sequence u_1 u_3 u_5 u_6 x_1) → (¬ (gl_and30 x_1 u_8 u_7 u_4 u_1 u_2 u_3 u_5 u_6 u_9)))))

def gl_existence42 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : α) (u_11 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (gl_existence41 u_6 u_2 u_7 u_5 u_9 u_3 u_4 u_10 u_11 x_1)))))

def gl_hasPrimeFactorization {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_existence14 u_1 u_3 u_5 x_1 u_2 u_4 u_6 u_7 u_8)))))

def gl_implication7986 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) (u_6 : GLBinaryRelation α) (u_7 : GLTernaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : α) : Prop :=
  (∀ (x_1 : GLBinaryRelation α), ((gl_sequence u_1 u_2 u_3 u_4 x_1) → ((gl_implication7981 x_1 u_5 u_6 u_7) → ((gl_fold u_1 u_8 u_2 u_2 x_1 u_3 u_4 u_9) → (gl_placeVal u_1 u_8 u_2 u_7 u_3 u_4 u_6 u_5 u_9)))))

def gl_implication7987 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) (u_6 : GLBinaryRelation α) (u_7 : GLTernaryRelation α) (u_8 : α) (u_9 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : GLBinaryRelation α), ((gl_sequence u_1 u_2 u_3 u_4 x_1) → ((gl_implication7981 x_1 u_5 u_6 u_7) → (∀ (x_2 : GLSet α), ((gl_interval u_1 u_2 u_3 u_4 x_2) → (∀ (x_3 : GLBinaryRelation α), ((gl_fXY x_3 x_2 u_1) → ((gl_implication58 u_3 x_1 x_3) → ((x_3 u_4 u_8) → ((gl_implication59 x_2 u_9 x_3 x_1 u_2) → (gl_placeVal u_1 u_9 u_2 u_7 u_3 u_4 u_6 u_5 u_8)))))))))))

def gl_rippleCarry {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) : Prop :=
  (((((gl_sequence u_1 u_3 u_4 u_6 u_7) ∧ (gl_sequence u_1 u_3 u_4 u_6 u_8)) ∧ (gl_sequence u_1 u_3 u_4 u_6 u_10)) ∧ (gl_implication8081 u_6 u_2 u_1 u_3 u_4 u_9)) ∧ (gl_implication8082 u_7 u_8 u_9 u_10 u_2 u_4 u_5))

def gl_existence43 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (gl_existence42 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_9 u_10 u_11 x_1)))))

def gl_implication6953 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : GLBinaryRelation α), ((gl_sequence u_1 u_2 u_3 x_1 x_2) → ((gl_primeseq u_1 u_2 u_4 u_5 u_6 x_2) → ((gl_ordered u_1 u_2 x_2) → ((gl_fold u_1 u_7 u_2 u_4 x_2 u_3 x_1 u_8) → (gl_hasPrimeFactorization u_1 u_7 u_2 u_4 u_3 u_5 u_6 u_8))))))))

def gl_adderSpec {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (gl_existence43 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_9 u_11 u_10 x_1)))))

def gl_implication8023 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (∀ (x_2 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_9 x_2) → (∀ (x_3 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_10 x_3) → (∀ (x_4 : α), ((u_2 u_6 x_4) → (∀ (x_5 : α), ((u_7 x_4 x_5) → (∀ (x_6 : α), ((u_11 u_5 x_6) → (∀ (x_7 : α), ((u_11 x_4 x_7) → ((gl_adderEq u_3 u_4 x_1 x_2 x_6 x_3 x_7 x_5) → (gl_adderSpec u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9 u_11 u_10))))))))))))))))

end GLExport
