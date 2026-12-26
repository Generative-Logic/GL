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

def gl_and23 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLTernaryRelation α) : Prop :=
  (((u_4 u_1 u_2 u_3) ∧ (u_4 u_5 u_6 u_7)) ∧ (u_9 u_7 u_8 u_3))

def gl_and25 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) : Prop :=
  ((u_1 = u_2) ∧ (u_3 = u_4))

def gl_and5 {α : Type u} (u_1 : α) (u_2 : GLSet α) (u_3 : α) : Prop :=
  ((u_2 u_1) ∧ (u_1 = u_3))

def gl_coprime {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((u_4 x_1 x_2 u_5) → (∀ (x_3 : α), ((u_4 x_1 x_3 u_6) → (u_3 u_2 x_1)))))))

def gl_existence0 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (u_3 u_2 x_1)))))

def gl_existence1 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : α) (u_4 : GLTernaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (u_4 u_2 u_3 x_1)))))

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

def gl_implication5156 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) : Prop :=
  ((u_1 = u_2) → (u_3 = u_4))

def gl_implication5157 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) : Prop :=
  ((¬ (u_1 = u_2)) → (¬ (u_3 = u_4)))

def gl_implication5188 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) : Prop :=
  ((¬ (u_1 = u_2)) → (u_1 = u_3))

def gl_implication58 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_2 u_1 x_1) → (u_3 u_1 x_1)))

def gl_implication59 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : GLBinaryRelation α) (u_5 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((u_2 x_1 x_2) → ((u_1 x_2) → (∀ (x_3 : α), ((u_3 x_1 x_3) → (∀ (x_4 : α), ((u_4 x_2 x_4) → (∀ (x_5 : α), ((u_5 x_3 x_4 x_5) → (u_3 x_2 x_5))))))))))))

def gl_implication69 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLSet α) : Prop :=
  (∀ (x_1 : α), ((u_2 x_1 u_1) → (¬ (u_3 x_1))))

def gl_implication7 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((u_2 x_1 x_2) → (∀ (x_3 : α), ((u_2 x_1 x_3) → (x_2 = x_3)))))))

def gl_implication75 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → (u_2 x_1 x_2)))

def gl_implication7946 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → (x_1 = u_2)))

def gl_implication7947 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → (x_2 = u_2)))

def gl_implication7948 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((x_1 = u_1) → (∀ (x_2 : α), ((x_2 = u_2) → (u_3 x_1 x_2)))))

def gl_implication7959 {α : Type u} (u_1 : GLSet α) (u_2 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (x_1 = u_2)))

def gl_implication7960 {α : Type u} (u_1 : α) (u_2 : GLSet α) : Prop :=
  (∀ (x_1 : α), ((x_1 = u_1) → (u_2 x_1)))

def gl_implication7962 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) : Prop :=
  ((¬ (u_1 = u_2)) → (u_3 u_1))

def gl_implication7963 {α : Type u} (u_1 : α) (u_2 : GLSet α) (u_3 : α) : Prop :=
  ((¬ (u_2 u_1)) → (u_1 = u_3))

def gl_implication9 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (¬ (u_3 x_1 u_2))))

def gl_inSequence {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (u_3 x_1 u_2)))))

def gl_or1 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) : Prop :=
  ((u_1 = u_2) ∨ (¬ (u_3 = u_4)))

def gl_or15 {α : Type u} (u_1 : α) (u_2 : GLSet α) (u_3 : α) : Prop :=
  ((u_2 u_1) ∨ (u_1 = u_3))

def gl_or4 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) : Prop :=
  ((u_1 = u_2) ∨ (u_1 = u_3))

def gl_preorder {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (u_2 u_3 x_1 u_4)))))

def gl_subset {α : Type u} (u_1 : GLSet α) (u_2 : GLSet α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (u_2 x_1)))

def gl_EnumerationRelationSet1 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLBinaryRelation α) : Prop :=
  (((gl_implication7946 u_3 u_1) ∧ (gl_implication7947 u_3 u_2)) ∧ (gl_implication7948 u_1 u_2 u_3))

def gl_EnumerationSet1 {α : Type u} (u_1 : α) (u_2 : GLSet α) : Prop :=
  ((gl_implication7959 u_2 u_1) ∧ (gl_implication7960 u_1 u_2))

def gl_and0 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : α) (u_5 : α) (u_6 : GLSet α) (u_7 : GLBinaryRelation α) (u_8 : GLTernaryRelation α) : Prop :=
  (((gl_implication58 u_1 u_2 u_3) ∧ (u_3 u_4 u_5)) ∧ (gl_implication59 u_6 u_7 u_3 u_2 u_8))

def gl_and12 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∧ (gl_preorder u_1 u_2 u_4 u_5))

def gl_and22 {α : Type u} (u_1 : α) (u_2 : GLSet α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) : Prop :=
  ((u_2 u_1) ∧ (gl_preorder u_3 u_4 u_1 u_5))

def gl_and26 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : GLTernaryRelation α) : Prop :=
  (((gl_preorder u_1 u_2 u_3 u_4) ∧ (gl_preorder u_1 u_2 u_4 u_5)) ∧ (gl_preorder u_1 u_6 u_4 u_5))

def gl_existence13 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLTernaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_and23 u_2 u_3 u_4 u_5 u_6 u_7 x_1 u_8 u_9)))))

def gl_identity {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) : Prop :=
  (((gl_implication0 u_2 u_1) ∧ (gl_implication30 u_2)) ∧ (gl_implication31 u_1 u_2))

def gl_implication13095 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) (u_6 : α) : Prop :=
  ((¬ (gl_preorder u_1 u_2 u_3 u_4)) → (gl_preorder u_1 u_5 u_6 u_4))

def gl_implication13099 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLBinaryRelation α) : Prop :=
  ((gl_implication75 u_1 u_2) → ((gl_implication75 u_2 u_1) → (u_1 = u_2)))

def gl_implication13148 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) : Prop :=
  ((u_1 = u_2) → (gl_preorder u_3 u_4 u_2 u_5))

def gl_implication13149 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (gl_preorder u_1 u_2 u_3 u_4)) → (¬ (u_5 = u_3)))

def gl_implication13192 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((¬ (gl_preorder u_1 u_2 u_3 u_4)) → (gl_preorder u_1 u_2 u_5 u_6))

def gl_implication13193 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (gl_preorder u_1 u_2 u_3 u_4)) → (gl_preorder u_1 u_2 u_5 u_4))

def gl_implication13194 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (gl_preorder u_1 u_2 u_3 u_4)) → (u_4 = u_5))

def gl_implication13195 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) : Prop :=
  ((¬ (u_1 = u_2)) → (gl_preorder u_3 u_4 u_5 u_1))

def gl_implication13197 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) : Prop :=
  ((¬ (u_1 = u_2)) → (gl_preorder u_3 u_4 u_1 u_5))

def gl_implication13202 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) : Prop :=
  ((¬ (gl_preorder u_1 u_2 u_3 u_4)) → (gl_preorder u_1 u_5 u_6 u_7))

def gl_implication13209 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) : Prop :=
  ((u_1 = u_2) → (gl_preorder u_3 u_4 u_5 u_6))

def gl_implication13210 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((¬ (gl_preorder u_1 u_2 u_3 u_4)) → (¬ (u_5 = u_6)))

def gl_implication13477 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (gl_preorder u_1 u_2 u_3 u_4)) → (gl_preorder u_1 u_2 u_5 u_3))

def gl_implication13478 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (gl_preorder u_1 u_2 u_3 u_4)) → (gl_preorder u_1 u_2 u_4 u_5))

def gl_implication161 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : GLSet α) : Prop :=
  (∀ (x_1 : α), ((¬ (gl_preorder u_1 u_2 u_3 x_1)) → (¬ (u_4 x_1))))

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

def gl_implication5154 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLBinaryRelation α) : Prop :=
  ((¬ (u_1 = u_2)) → (gl_inSequence u_3 u_2 u_4))

def gl_implication5155 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : α) : Prop :=
  ((¬ (gl_inSequence u_1 u_2 u_3)) → (u_4 = u_2))

def gl_implication5451 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (gl_preorder u_1 u_2 u_3 u_4)) → (u_5 = u_4))

def gl_implication5452 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) : Prop :=
  ((¬ (u_1 = u_2)) → (gl_preorder u_3 u_4 u_5 u_2))

def gl_implication5544 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((¬ (gl_preorder u_1 u_2 u_3 u_4)) → (u_5 = u_6))

def gl_implication5545 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) : Prop :=
  ((¬ (u_1 = u_2)) → (gl_preorder u_3 u_4 u_5 u_6))

def gl_implication6 {α : Type u} (u_1 : GLSet α) (u_2 : GLSet α) (u_3 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (gl_existence0 u_2 x_1 u_3)))

def gl_implication6549 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → ((gl_preorder u_1 u_2 x_1 u_3) → (gl_or4 x_1 u_4 u_3))))

def gl_implication70 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → ((u_3 x_1 u_2) → (gl_inSequence u_1 u_2 u_3))))

def gl_implication74 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLSet α) (u_3 : GLTernaryRelation α) (u_4 : α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → (gl_preorder u_2 u_3 x_1 u_4)))

def gl_implication76 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : GLBinaryRelation α) (u_5 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((gl_preorder u_1 u_2 x_1 u_3) → (∀ (x_2 : α), ((u_4 x_1 x_2) → (u_5 x_1 x_2)))))

def gl_implication79 {α : Type u} (u_1 : GLSet α) (u_2 : GLSet α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : GLSet α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → ((gl_preorder u_2 u_3 x_1 u_4) → (u_5 x_1))))

def gl_implication7964 {α : Type u} (u_1 : GLSet α) (u_2 : GLSet α) (u_3 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (gl_or15 x_1 u_2 u_3)))

def gl_implication7965 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLSet α) : Prop :=
  (∀ (x_1 : α), ((gl_or15 x_1 u_1 u_2) → (u_3 x_1)))

def gl_implication7967 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) : Prop :=
  ((¬ (gl_and25 u_1 u_2 u_3 u_4)) → (u_5 u_1 u_3))

def gl_implication7968 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (u_3 u_1 u_2)) → (gl_and25 u_1 u_4 u_2 u_5))

def gl_implication7972 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) (u_6 : GLSet α) : Prop :=
  (∀ (x_1 : α), ((gl_preorder u_1 u_2 u_3 x_1) → ((gl_preorder u_1 u_2 x_1 u_4) → ((gl_preorder u_1 u_5 x_1 u_4) → (u_6 x_1)))))

def gl_or0 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : α) : Prop :=
  ((gl_inSequence u_1 u_2 u_3) ∨ (u_4 = u_2))

def gl_or10 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) : Prop :=
  ((u_1 = u_2) ∨ (gl_preorder u_3 u_4 u_5 u_6))

def gl_or16 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : α) (u_5 : α) : Prop :=
  ((u_3 u_1 u_2) ∨ (gl_and25 u_1 u_4 u_2 u_5))

def gl_or31 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) (u_6 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (gl_preorder u_1 u_5 u_6 u_4))

def gl_or33 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (¬ (u_5 = u_3)))

def gl_or34 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (¬ (u_5 = u_4)))

def gl_or35 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (gl_preorder u_1 u_2 u_5 u_6))

def gl_or36 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (gl_preorder u_1 u_2 u_5 u_4))

def gl_or37 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) : Prop :=
  ((u_1 = u_2) ∨ (gl_preorder u_3 u_4 u_5 u_1))

def gl_or38 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) : Prop :=
  ((u_1 = u_2) ∨ (gl_preorder u_3 u_4 u_1 u_5))

def gl_or39 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (¬ (u_4 = u_5)))

def gl_or41 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (gl_preorder u_1 u_5 u_6 u_7))

def gl_or42 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) (u_6 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (gl_preorder u_1 u_5 u_4 u_6))

def gl_or43 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (¬ (u_3 = u_5)))

def gl_or45 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (¬ (u_5 = u_6)))

def gl_or49 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (gl_preorder u_1 u_2 u_3 u_5))

def gl_or53 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (gl_preorder u_1 u_2 u_4 u_5))

def gl_or54 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (gl_preorder u_1 u_2 u_4 u_3))

def gl_or7 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) : Prop :=
  ((u_1 = u_2) ∨ (gl_preorder u_3 u_4 u_5 u_2))

def gl_ordered {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_3 x_1 x_2) → (∀ (x_3 : α) (x_4 : α), ((u_3 x_3 x_4) → ((gl_preorder u_1 u_2 x_1 x_3) → (gl_preorder u_1 u_2 x_4 x_2))))))

def gl_strictOrder {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∧ (¬ (u_3 = u_4)))

def gl_addToSet {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLSet α) : Prop :=
  ((gl_implication7964 u_3 u_1 u_2) ∧ (gl_implication7965 u_1 u_2 u_3))

def gl_and24 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLTernaryRelation α) (u_8 : GLSet α) : Prop :=
  (((u_4 u_1 u_2 u_3) ∧ (u_7 u_3 u_5 u_6)) ∧ (gl_strictOrder u_8 u_7 u_5 u_2))

def gl_bezEq {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_existence13 u_1 u_5 u_6 x_1 u_3 u_7 u_8 u_4 u_2)))))

def gl_divisorSet {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : GLSet α) : Prop :=
  ((((gl_implication41 u_6 u_1 u_2 u_4) ∧ (gl_implication42 u_6 u_1 u_2 u_5)) ∧ (gl_implication42 u_6 u_1 u_3 u_5)) ∧ (gl_implication7972 u_1 u_2 u_4 u_5 u_3 u_6))

def gl_fXY {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLSet α) (u_3 : GLSet α) : Prop :=
  ((((gl_implication0 u_1 u_2) ∧ (gl_implication1 u_1 u_3)) ∧ (gl_implication6 u_2 u_3 u_1)) ∧ (gl_implication7 u_2 u_1))

def gl_fXYZ {α : Type u} (u_1 : GLTernaryRelation α) (u_2 : GLSet α) (u_3 : GLSet α) (u_4 : GLSet α) : Prop :=
  (((((gl_implication11 u_1 u_2) ∧ (gl_implication12 u_1 u_3)) ∧ (gl_implication13 u_1 u_4)) ∧ (gl_implication18 u_2 u_3 u_4 u_1)) ∧ (gl_implication19 u_2 u_3 u_1))

def gl_implication13121 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) : Prop :=
  ((¬ (gl_strictOrder u_1 u_2 u_3 u_4)) → (u_4 = u_3))

def gl_implication13122 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) : Prop :=
  ((¬ (u_1 = u_2)) → (gl_strictOrder u_3 u_4 u_2 u_1))

def gl_implication13319 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) : Prop :=
  ((¬ (gl_strictOrder u_1 u_2 u_3 u_4)) → (gl_preorder u_1 u_5 u_4 u_3))

def gl_implication13320 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) : Prop :=
  ((¬ (gl_preorder u_1 u_2 u_3 u_4)) → (gl_strictOrder u_1 u_5 u_4 u_3))

def gl_implication13587 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((¬ (gl_preorder u_1 u_2 u_3 u_4)) → (gl_strictOrder u_1 u_2 u_5 u_6))

def gl_implication60 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : α) (u_5 : α) (u_6 : GLSet α) (u_7 : GLBinaryRelation α) (u_8 : GLTernaryRelation α) : Prop :=
  ((gl_implication58 u_1 u_2 u_3) → ((u_3 u_4 u_5) → ((gl_implication59 u_6 u_7 u_3 u_2 u_8) → (gl_and0 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8))))

def gl_implication6552 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) → ((¬ (u_3 = u_4)) → (gl_strictOrder u_1 u_2 u_3 u_4)))

def gl_implication7969 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLBinaryRelation α) (u_3 : α) (u_4 : α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → (gl_or16 x_1 x_2 u_2 u_3 u_4)))

def gl_implication7970 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : α) (u_3 : α) (u_4 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((gl_or16 x_1 x_2 u_1 u_2 u_3) → (u_4 x_1 x_2)))

def gl_interval {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLSet α) : Prop :=
  (((((gl_implication41 u_5 u_1 u_2 u_3) ∧ (gl_implication42 u_5 u_1 u_2 u_4)) ∧ (gl_implication43 u_1 u_2 u_3 u_4 u_5)) ∧ (u_1 u_3)) ∧ (u_1 u_4))

def gl_limitSequence {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : GLBinaryRelation α) (u_5 : GLBinaryRelation α) : Prop :=
  (((gl_implication74 u_5 u_1 u_2 u_3) ∧ (gl_implication75 u_5 u_4)) ∧ (gl_implication76 u_1 u_2 u_3 u_4 u_5))

def gl_limitSet {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLSet α) (u_4 : α) (u_5 : GLSet α) : Prop :=
  (((gl_subset u_5 u_3) ∧ (gl_implication42 u_5 u_1 u_2 u_4)) ∧ (gl_implication79 u_3 u_1 u_2 u_4 u_5))

def gl_minimum {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLSet α) (u_4 : α) : Prop :=
  ((u_3 u_4) ∧ (gl_implication41 u_3 u_1 u_2 u_4))

def gl_or32 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) : Prop :=
  ((u_1 = u_2) ∨ (gl_strictOrder u_3 u_4 u_2 u_1))

def gl_or40 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (gl_strictOrder u_1 u_2 u_4 u_5))

def gl_or44 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) (u_6 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (gl_strictOrder u_1 u_5 u_6 u_3))

def gl_or46 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) (u_6 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (gl_strictOrder u_1 u_5 u_3 u_6))

def gl_or47 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (gl_strictOrder u_1 u_5 u_4 u_3))

def gl_or48 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (gl_strictOrder u_1 u_5 u_3 u_4))

def gl_or55 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) : Prop :=
  (((gl_strictOrder u_1 u_2 u_3 u_4) ∨ (u_3 = u_4)) ∨ (gl_strictOrder u_1 u_2 u_4 u_3))

def gl_or58 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((gl_strictOrder u_1 u_2 u_3 u_4) ∨ (gl_preorder u_1 u_2 u_5 u_6))

def gl_or59 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) (u_6 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (gl_strictOrder u_1 u_5 u_6 u_4))

def gl_prime {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_5 u_6) ∧ (gl_implication6549 u_1 u_3 u_6 u_4))

def gl_NaturalNumbers {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : GLTernaryRelation α) : Prop :=
  ((((((((((((((u_1 u_2) ∧ (gl_fXY u_3 u_1 u_1)) ∧ (gl_implication9 u_1 u_2 u_3)) ∧ (gl_implication10 u_1 u_3)) ∧ (gl_fXYZ u_4 u_1 u_1 u_1)) ∧ (gl_implication21 u_1 u_2 u_4)) ∧ (gl_implication22 u_1 u_2 u_4)) ∧ (gl_implication23 u_1 u_3 u_4)) ∧ (gl_implication24 u_1 u_3 u_4)) ∧ (gl_fXYZ u_5 u_1 u_1 u_1)) ∧ (gl_implication25 u_1 u_2 u_5)) ∧ (gl_implication26 u_2 u_1 u_5)) ∧ (gl_implication27 u_1 u_3 u_5 u_4)) ∧ (gl_implication28 u_1 u_3 u_5 u_4))

def gl_appendToSequence {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLBinaryRelation α) : Prop :=
  ((gl_implication7969 u_4 u_3 u_1 u_2) ∧ (gl_implication7970 u_3 u_1 u_2 u_4))

def gl_existence10 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLSet α) (u_4 : α) (u_5 : α) : Prop :=
  (¬ (∀ (x_1 : GLSet α), ((gl_limitSet u_1 u_2 u_3 u_4 x_1) → (¬ (¬ (gl_interval u_1 u_2 u_4 u_5 x_1))))))

def gl_existence15 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLTernaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_and24 u_2 u_3 x_1 u_4 u_5 u_6 u_7 u_1)))))

def gl_existence2 {α : Type u} (u_1 : GLSet α) (u_2 : GLSet α) (u_3 : α) (u_4 : GLBinaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLTernaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_fXY x_1 u_1 u_2) → (¬ (gl_and0 u_3 u_4 x_1 u_5 u_6 u_1 u_7 u_8)))))

def gl_existence338 {α : Type u} (u_1 : α) (u_2 : GLSet α) (u_3 : GLTernaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLSet α), ((gl_EnumerationSet1 u_1 x_1) → (¬ (gl_interval u_2 u_3 u_1 u_1 x_1)))))

def gl_existence452 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) : Prop :=
  (¬ (∀ (x_1 : GLSet α), ((gl_addToSet u_1 u_2 x_1) → (¬ (gl_interval u_3 u_4 u_5 u_2 x_1)))))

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

def gl_implication6548 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((u_1 x_2) → (∀ (x_3 : α), ((u_3 u_2 x_3 x_1) → (∀ (x_4 : α), ((u_3 u_4 x_4 x_2) → ((u_6 x_2 u_5 x_1) → (gl_bezEq u_1 u_6 u_3 u_5 u_2 x_3 u_4 x_4))))))))))

def gl_implication7975 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLSet α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_minimum u_1 u_2 u_3 x_1))))

def gl_implication8 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLSet α) (u_3 : GLSet α) : Prop :=
  ((gl_implication0 u_1 u_2) → ((gl_implication1 u_1 u_3) → ((gl_implication6 u_2 u_3 u_1) → ((gl_implication7 u_2 u_1) → (gl_fXY u_1 u_2 u_3)))))

def gl_or12 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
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

def gl_existence12 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : GLBinaryRelation α) (u_5 : α) (u_6 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_limitSequence u_1 u_2 u_3 u_4 x_1) → (¬ (¬ (gl_sequence u_1 u_2 u_5 u_6 x_1))))))

def gl_existence14 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_or12 u_1 u_2 u_3 u_4 u_5 u_6 u_7 x_1)))))

def gl_existence388 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_EnumerationRelationSet1 u_1 u_2 x_1) → (¬ (gl_sequence u_3 u_4 u_1 u_1 x_1)))))

def gl_existence448 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : GLBinaryRelation α) (u_5 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_limitSequence u_1 u_2 u_3 u_4 x_1) → (¬ (gl_appendToSequence u_3 u_5 x_1 u_4)))))

def gl_existence449 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : GLBinaryRelation α) (u_5 : α) (u_6 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_limitSequence u_1 u_2 u_3 u_4 x_1) → (¬ (gl_appendToSequence u_5 u_6 x_1 u_4)))))

def gl_existence450 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : GLBinaryRelation α) (u_5 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_limitSequence u_1 u_2 u_3 u_4 x_1) → (¬ (gl_appendToSequence u_3 u_5 u_4 x_1)))))

def gl_existence451 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : GLBinaryRelation α) (u_5 : α) (u_6 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_limitSequence u_1 u_2 u_3 u_4 x_1) → (¬ (gl_appendToSequence u_5 u_6 u_4 x_1)))))

def gl_existence454 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) : Prop :=
  (¬ (∀ (x_1 : GLSet α), ((gl_divisorSet u_1 u_2 u_3 u_4 u_5 x_1) → (¬ (gl_hasMinimum u_1 u_2 x_1)))))

def gl_existence455 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLSet α) (u_5 : GLTernaryRelation α) (u_6 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_appendToSequence u_1 u_2 u_3 x_1) → (¬ (gl_sequence u_4 u_5 u_6 u_1 x_1)))))

def gl_fold {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : GLBinaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  (¬ (∀ (x_1 : GLSet α), ((gl_interval u_1 u_3 u_6 u_7 x_1) → (¬ (gl_existence2 x_1 u_1 u_6 u_5 u_7 u_8 u_2 u_4)))))

def gl_implication47 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : GLSet α), ((gl_interval u_1 u_2 u_3 u_4 x_1) → ((gl_fXY u_5 x_1 u_1) → (gl_sequence u_1 u_2 u_3 u_4 u_5))))

def gl_implication49 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : GLSet α), ((gl_interval u_1 u_2 u_3 u_4 x_1) → ((gl_implication0 u_5 x_1) → ((gl_implication1 u_5 u_1) → ((gl_implication6 x_1 u_1 u_5) → ((gl_implication7 x_1 u_5) → (gl_sequence u_1 u_2 u_3 u_4 u_5)))))))

def gl_implication62 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLSet α) (u_3 : GLSet α) (u_4 : α) (u_5 : GLBinaryRelation α) (u_6 : α) (u_7 : α) (u_8 : GLBinaryRelation α) (u_9 : GLTernaryRelation α) : Prop :=
  ((gl_fXY u_1 u_2 u_3) → ((gl_and0 u_4 u_5 u_1 u_6 u_7 u_2 u_8 u_9) → (gl_existence2 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9)))

def gl_implication6546 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((gl_bezEq u_1 u_2 u_3 u_4 u_5 x_1 u_6 x_2) → (gl_or12 u_1 u_2 u_3 u_4 u_5 x_1 u_6 x_2)))

def gl_implication6547 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((gl_bezEq u_1 u_2 u_3 u_4 u_5 x_1 u_6 x_2) → (gl_or12 u_1 u_2 u_3 u_4 u_6 x_2 u_5 x_1)))

def gl_implication7971 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLBinaryRelation α) (u_3 : α) (u_4 : α) : Prop :=
  ((gl_implication7969 u_1 u_2 u_3 u_4) → ((gl_implication7970 u_2 u_3 u_4 u_1) → (gl_appendToSequence u_3 u_4 u_2 u_1)))

def gl_implication7979 {α : Type u} (u_1 : GLSet α) (u_2 : GLSet α) (u_3 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → ((u_2 x_1) → ((gl_implication41 u_2 u_1 u_3 x_1) → (gl_hasMinimum u_1 u_3 u_2)))))

def gl_remainder {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_existence15 u_1 x_1 u_5 u_3 u_6 u_4 u_2)))))

def gl_bez1 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_existence14 u_1 u_2 u_3 u_4 u_5 x_1 u_6)))))

def gl_existence16 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_remainder u_1 u_2 u_3 u_4 u_5 x_1)))))

def gl_existence453 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLBinaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : GLTernaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_EnumerationRelationSet1 u_1 u_2 x_1) → (¬ (gl_fold u_3 u_4 u_5 u_6 x_1 u_1 u_1 u_2)))))

def gl_existence456 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLSet α) (u_5 : GLBinaryRelation α) (u_6 : GLTernaryRelation α) (u_7 : GLTernaryRelation α) (u_8 : α) (u_9 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_appendToSequence u_1 u_2 u_3 x_1) → (¬ (gl_fold u_4 u_5 u_6 u_7 x_1 u_8 u_1 u_9)))))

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

def gl_existence446 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) (u_6 : GLTernaryRelation α) (u_7 : α) (u_8 : α) (u_9 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_sequence u_1 u_2 u_3 u_4 x_1) → (¬ (gl_primeFactorSeq u_1 u_5 u_2 u_6 u_3 u_7 u_8 u_4 x_1 u_9)))))

def gl_implication6545 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((u_1 x_2) → ((gl_or12 u_1 u_2 u_3 u_4 u_5 x_1 u_6 x_2) → (gl_bez1 u_1 u_2 u_3 u_4 u_5 u_6))))))

def gl_implication6587 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((u_1 x_2) → (∀ (x_3 : α), ((u_1 x_3) → ((u_3 x_2 u_2 x_3) → ((u_5 x_3 x_1 u_4) → ((gl_strictOrder u_1 u_5 x_1 u_2) → (gl_existence16 u_1 u_5 u_3 u_4 u_2))))))))))

def gl_implication7980 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) (u_6 : GLTernaryRelation α) (u_7 : α) (u_8 : α) (u_9 : GLBinaryRelation α) (u_10 : α) : Prop :=
  ((gl_sequence u_1 u_2 u_3 u_4 u_5) → ((gl_primeseq u_1 u_2 u_6 u_7 u_8 u_5) → ((gl_ordered u_1 u_2 u_5) → ((gl_fold u_1 u_9 u_2 u_6 u_5 u_3 u_4 u_10) → (gl_primeFactorSeq u_1 u_9 u_2 u_6 u_3 u_7 u_8 u_4 u_5 u_10)))))

def gl_existence447 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : GLBinaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_existence446 u_1 u_2 u_3 x_1 u_4 u_5 u_6 u_7 u_8)))))

def gl_implication13115 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : GLBinaryRelation α), ((gl_sequence u_1 u_2 u_3 x_1 x_2) → ((gl_primeseq u_1 u_2 u_4 u_5 u_6 x_2) → ((gl_ordered u_1 u_2 x_2) → ((gl_fold u_1 u_7 u_2 u_4 x_2 u_3 x_1 u_8) → (gl_existence447 u_1 u_2 u_3 u_7 u_4 u_5 u_6 u_8))))))))

end GLExport
