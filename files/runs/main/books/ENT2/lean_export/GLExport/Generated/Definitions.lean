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

def gl_and5 {α : Type u} (u_1 : α) (u_2 : GLSet α) (u_3 : α) : Prop :=
  ((u_2 u_1) ∧ (u_1 = u_3))

def gl_coprime {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((u_4 x_1 x_2 u_5) → (∀ (x_3 : α), ((u_4 x_1 x_3 u_6) → (u_3 u_2 x_1)))))))

def gl_even {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (u_2 x_1 u_3 u_4)))))

def gl_existence0 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (u_3 u_2 x_1)))))

def gl_existence1 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : α) (u_4 : GLTernaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (u_4 u_2 u_3 x_1)))))

def gl_existence37 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : GLTernaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_3 u_1 x_1 u_2) → (¬ (u_6 u_4 x_1 u_5)))))

def gl_existence38 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_3 u_1 u_2 x_1) → (¬ (u_3 u_4 u_5 x_1)))))

def gl_existence44 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_3 u_1 u_2 x_1) → (¬ (u_3 u_4 x_1 u_5)))))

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

def gl_implication6531 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → (x_1 = u_2)))

def gl_implication6532 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → (x_2 = u_2)))

def gl_implication6533 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((x_1 = u_1) → (∀ (x_2 : α), ((x_2 = u_2) → (u_3 x_1 x_2)))))

def gl_implication6535 {α : Type u} (u_1 : GLSet α) (u_2 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (x_1 = u_2)))

def gl_implication6536 {α : Type u} (u_1 : α) (u_2 : GLSet α) : Prop :=
  (∀ (x_1 : α), ((x_1 = u_1) → (u_2 x_1)))

def gl_implication6539 {α : Type u} (u_1 : α) (u_2 : GLSet α) (u_3 : α) : Prop :=
  ((¬ (u_2 u_1)) → (u_1 = u_3))

def gl_implication69 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLSet α) : Prop :=
  (∀ (x_1 : α), ((u_2 x_1 u_1) → (¬ (u_3 x_1))))

def gl_implication7 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((u_2 x_1 x_2) → (∀ (x_3 : α), ((u_2 x_1 x_3) → (x_2 = x_3)))))))

def gl_implication7186 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) : Prop :=
  (∀ (x_1 : α), ((u_3 u_1 u_2 x_1) → (¬ (u_3 u_4 u_5 x_1))))

def gl_implication7234 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : GLSet α) : Prop :=
  (∀ (x_1 : α), ((u_3 x_1 u_1 u_2) → (¬ (u_4 x_1))))

def gl_implication75 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → (u_2 x_1 x_2)))

def gl_implication9 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (¬ (u_3 x_1 u_2))))

def gl_inSequence {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (u_3 x_1 u_2)))))

def gl_oddFree {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_2 x_1 x_2 u_4) → (∀ (x_3 : α) (x_4 : α), ((u_2 x_3 u_3 x_4) → ((u_1 x_4 x_2) → (x_1 = u_4))))))

def gl_or1 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) : Prop :=
  ((u_1 = u_2) ∨ (¬ (u_3 = u_4)))

def gl_or12 {α : Type u} (u_1 : α) (u_2 : GLSet α) (u_3 : α) : Prop :=
  ((u_2 u_1) ∨ (u_1 = u_3))

def gl_or4 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) : Prop :=
  ((u_1 = u_2) ∨ (u_1 = u_3))

def gl_preorder {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (u_2 u_3 x_1 u_4)))))

def gl_residual {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : GLTernaryRelation α) : Prop :=
  (u_4 u_3 u_2 u_1)

def gl_subset {α : Type u} (u_1 : GLSet α) (u_2 : GLSet α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (u_2 x_1)))

def gl_EnumerationRelationSet1 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLBinaryRelation α) : Prop :=
  (((gl_implication6531 u_3 u_1) ∧ (gl_implication6532 u_3 u_2)) ∧ (gl_implication6533 u_1 u_2 u_3))

def gl_EnumerationSet1 {α : Type u} (u_1 : α) (u_2 : GLSet α) : Prop :=
  ((gl_implication6535 u_2 u_1) ∧ (gl_implication6536 u_1 u_2))

def gl_and0 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : α) (u_5 : α) (u_6 : GLSet α) (u_7 : GLBinaryRelation α) (u_8 : GLTernaryRelation α) : Prop :=
  (((gl_implication58 u_1 u_2 u_3) ∧ (u_3 u_4 u_5)) ∧ (gl_implication59 u_6 u_7 u_3 u_2 u_8))

def gl_and12 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∧ (gl_preorder u_1 u_2 u_4 u_5))

def gl_and22 {α : Type u} (u_1 : α) (u_2 : GLSet α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) : Prop :=
  ((u_2 u_1) ∧ (gl_preorder u_3 u_4 u_1 u_5))

def gl_and3 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : α) : Prop :=
  ((gl_existence0 u_1 u_2 u_3) ∧ (¬ (u_3 u_2 u_4)))

def gl_and30 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) : Prop :=
  ((gl_even u_1 u_2 u_3 u_4) ∧ (u_6 u_4 u_5))

def gl_cd {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∧ (gl_preorder u_1 u_2 u_3 u_5))

def gl_existence13 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLTernaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_and24 u_2 u_3 u_4 u_5 u_6 u_7 x_1 u_8 u_9)))))

def gl_existence45 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_3 u_1 u_2 x_1) → (¬ (gl_existence44 u_4 u_5 u_3 u_6 x_1)))))

def gl_identity {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) : Prop :=
  (((gl_implication0 u_2 u_1) ∧ (gl_implication30 u_2)) ∧ (gl_implication31 u_1 u_2))

def gl_implication161 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : GLSet α) : Prop :=
  (∀ (x_1 : α), ((¬ (gl_preorder u_1 u_2 u_3 x_1)) → (¬ (u_4 x_1))))

def gl_implication18 {α : Type u} (u_1 : GLSet α) (u_2 : GLSet α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((u_2 x_2) → (gl_existence1 u_3 x_1 x_2 u_4)))))

def gl_implication184 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLSet α) (u_3 : GLSet α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → (gl_and20 x_1 u_2 x_2 u_3)))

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

def gl_implication6540 {α : Type u} (u_1 : GLSet α) (u_2 : GLSet α) (u_3 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (gl_or12 x_1 u_2 u_3)))

def gl_implication6541 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLSet α) : Prop :=
  (∀ (x_1 : α), ((gl_or12 x_1 u_1 u_2) → (u_3 x_1)))

def gl_implication6544 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) : Prop :=
  ((¬ (gl_and23 u_1 u_2 u_3 u_4)) → (u_5 u_1 u_3))

def gl_implication6545 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (u_3 u_1 u_2)) → (gl_and23 u_1 u_4 u_2 u_5))

def gl_implication6569 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) (u_6 : GLSet α) : Prop :=
  (∀ (x_1 : α), ((gl_preorder u_1 u_2 u_3 x_1) → ((gl_preorder u_1 u_2 x_1 u_4) → ((gl_preorder u_1 u_5 x_1 u_4) → (u_6 x_1)))))

def gl_implication6617 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → ((gl_preorder u_1 u_2 x_1 u_3) → (gl_or4 x_1 u_4 u_3))))

def gl_implication6809 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLBinaryRelation α) : Prop :=
  ((gl_implication75 u_1 u_2) → ((gl_implication75 u_2 u_1) → (u_1 = u_2)))

def gl_implication6853 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) : Prop :=
  ((¬ (gl_preorder u_1 u_2 u_3 u_4)) → (gl_preorder u_1 u_5 u_6 u_7))

def gl_implication6892 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) : Prop :=
  ((¬ (gl_preorder u_1 u_2 u_3 u_4)) → (gl_preorder u_1 u_2 u_4 u_3))

def gl_implication6965 {α : Type u} (u_1 : GLSet α) (u_2 : GLSet α) : Prop :=
  ((gl_subset u_1 u_2) → ((gl_subset u_2 u_1) → (u_1 = u_2)))

def gl_implication70 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → ((u_3 x_1 u_2) → (gl_inSequence u_1 u_2 u_3))))

def gl_implication7013 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (gl_preorder u_1 u_2 u_3 u_4)) → (u_4 = u_5))

def gl_implication7014 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) : Prop :=
  ((¬ (u_1 = u_2)) → (gl_preorder u_3 u_4 u_5 u_1))

def gl_implication7031 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) : Prop :=
  ((¬ (u_1 = u_2)) → (gl_preorder u_3 u_4 u_1 u_5))

def gl_implication7032 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((¬ (gl_preorder u_1 u_2 u_3 u_4)) → (gl_preorder u_1 u_2 u_5 u_6))

def gl_implication7033 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) : Prop :=
  ((u_1 = u_2) → (gl_preorder u_3 u_4 u_2 u_5))

def gl_implication7113 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) (u_6 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → ((gl_preorder u_1 u_2 x_1 u_3) → ((gl_preorder u_1 u_2 x_1 u_4) → (gl_preorder u_1 u_5 x_1 u_6)))))

def gl_implication7118 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → ((gl_preorder u_1 u_2 u_3 x_1) → ((gl_preorder u_1 u_2 u_4 x_1) → ((gl_preorder u_1 u_5 u_6 x_1) → (gl_preorder u_1 u_5 u_7 x_1))))))

def gl_implication7184 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_3 u_1 x_1 u_2) → ((u_6 u_4 x_1 u_5) → (gl_existence37 u_1 u_2 u_3 u_4 u_5 u_6))))

def gl_implication7235 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : α) (u_4 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → ((u_4 x_1 u_2 u_3) → (gl_even u_1 u_4 u_2 u_3))))

def gl_implication7237 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLSet α) (u_3 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → ((gl_inSequence u_2 x_1 u_3) → (x_2 = x_1))))

def gl_implication7251 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLSet α) (u_3 : GLBinaryRelation α) (u_4 : α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → ((gl_inSequence u_2 x_1 u_3) → (x_2 = u_4))))

def gl_implication74 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLSet α) (u_3 : GLTernaryRelation α) (u_4 : α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → (gl_preorder u_2 u_3 x_1 u_4)))

def gl_implication76 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : GLBinaryRelation α) (u_5 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((gl_preorder u_1 u_2 x_1 u_3) → (∀ (x_2 : α), ((u_4 x_1 x_2) → (u_5 x_1 x_2)))))

def gl_implication79 {α : Type u} (u_1 : GLSet α) (u_2 : GLSet α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : GLSet α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → ((gl_preorder u_2 u_3 x_1 u_4) → (u_5 x_1))))

def gl_or0 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : α) : Prop :=
  ((gl_inSequence u_1 u_2 u_3) ∨ (u_4 = u_2))

def gl_or10 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) : Prop :=
  ((u_1 = u_2) ∨ (gl_preorder u_3 u_4 u_5 u_6))

def gl_or13 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : α) (u_5 : α) : Prop :=
  ((u_3 u_1 u_2) ∨ (gl_and23 u_1 u_4 u_2 u_5))

def gl_or17 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (gl_preorder u_1 u_5 u_6 u_7))

def gl_or18 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (gl_preorder u_1 u_2 u_4 u_3))

def gl_or20 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (gl_preorder u_1 u_2 u_4 u_5))

def gl_or21 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (¬ (u_5 = u_6)))

def gl_or22 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) : Prop :=
  ((u_1 = u_2) ∨ (gl_preorder u_3 u_4 u_5 u_1))

def gl_or23 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) : Prop :=
  ((u_1 = u_2) ∨ (gl_preorder u_3 u_4 u_1 u_5))

def gl_or24 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (gl_preorder u_1 u_2 u_5 u_6))

def gl_or25 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (¬ (u_5 = u_3)))

def gl_or7 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) : Prop :=
  ((u_1 = u_2) ∨ (gl_preorder u_3 u_4 u_5 u_2))

def gl_ordered {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_3 x_1 x_2) → (∀ (x_3 : α) (x_4 : α), ((u_3 x_3 x_4) → ((gl_preorder u_1 u_2 x_1 x_3) → (gl_preorder u_1 u_2 x_4 x_2))))))

def gl_sqLe {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_3 u_4 u_4 x_1) → (¬ (gl_preorder u_1 u_2 x_1 u_5)))))

def gl_strictOrder {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∧ (¬ (u_3 = u_4)))

def gl_addToSet {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLSet α) : Prop :=
  ((gl_implication6540 u_3 u_1 u_2) ∧ (gl_implication6541 u_1 u_2 u_3))

def gl_and26 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLTernaryRelation α) (u_8 : GLSet α) : Prop :=
  (((u_4 u_1 u_2 u_3) ∧ (u_7 u_3 u_5 u_6)) ∧ (gl_strictOrder u_8 u_7 u_5 u_2))

def gl_bezEq {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_existence13 u_1 u_5 u_6 x_1 u_3 u_7 u_8 u_4 u_2)))))

def gl_divisorSet {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : GLSet α) : Prop :=
  ((((gl_implication41 u_6 u_1 u_2 u_4) ∧ (gl_implication42 u_6 u_1 u_2 u_5)) ∧ (gl_implication42 u_6 u_1 u_3 u_5)) ∧ (gl_implication6569 u_1 u_2 u_4 u_5 u_3 u_6))

def gl_existence27 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_EnumerationRelationSet1 u_1 u_2 x_1) → (¬ (x_1 = u_3)))))

def gl_existence28 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_EnumerationRelationSet1 u_1 u_2 x_1) → (¬ (u_3 = x_1)))))

def gl_existence46 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : GLTernaryRelation α) (u_7 : α) (u_8 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_3 u_1 u_2 x_1) → (¬ (gl_existence45 u_4 u_5 u_6 u_7 x_1 u_8)))))

def gl_fXY {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLSet α) (u_3 : GLSet α) : Prop :=
  ((((gl_implication0 u_1 u_2) ∧ (gl_implication1 u_1 u_3)) ∧ (gl_implication6 u_2 u_3 u_1)) ∧ (gl_implication7 u_2 u_1))

def gl_fXYZ {α : Type u} (u_1 : GLTernaryRelation α) (u_2 : GLSet α) (u_3 : GLSet α) (u_4 : GLSet α) : Prop :=
  (((((gl_implication11 u_1 u_2) ∧ (gl_implication12 u_1 u_3)) ∧ (gl_implication13 u_1 u_4)) ∧ (gl_implication18 u_2 u_3 u_4 u_1)) ∧ (gl_implication19 u_2 u_3 u_1))

def gl_gcd {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (((gl_preorder u_1 u_3 u_6 u_4) ∧ (gl_preorder u_1 u_3 u_6 u_5)) ∧ (gl_implication7113 u_1 u_3 u_4 u_5 u_2 u_6))

def gl_implication198 {α : Type u} (u_1 : GLSet α) (u_2 : GLSet α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (gl_and22 x_1 u_2 u_3 u_4 u_5)))

def gl_implication60 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : α) (u_5 : α) (u_6 : GLSet α) (u_7 : GLBinaryRelation α) (u_8 : GLTernaryRelation α) : Prop :=
  ((gl_implication58 u_1 u_2 u_3) → ((u_3 u_4 u_5) → ((gl_implication59 u_6 u_7 u_3 u_2 u_8) → (gl_and0 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8))))

def gl_implication6546 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLBinaryRelation α) (u_3 : α) (u_4 : α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → (gl_or13 x_1 x_2 u_2 u_3 u_4)))

def gl_implication6547 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : α) (u_3 : α) (u_4 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((gl_or13 x_1 x_2 u_1 u_2 u_3) → (u_4 x_1 x_2)))

def gl_implication6577 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) → ((¬ (u_3 = u_4)) → (gl_strictOrder u_1 u_2 u_3 u_4)))

def gl_implication6811 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) : Prop :=
  ((¬ (u_1 = u_2)) → (gl_strictOrder u_3 u_4 u_1 u_2))

def gl_implication6847 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) : Prop :=
  ((¬ (gl_preorder u_1 u_2 u_3 u_4)) → (gl_strictOrder u_1 u_5 u_4 u_3))

def gl_implication6895 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((¬ (gl_strictOrder u_1 u_2 u_3 u_4)) → (gl_preorder u_1 u_2 u_5 u_6))

def gl_implication6896 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((¬ (gl_preorder u_1 u_2 u_3 u_4)) → (gl_strictOrder u_1 u_2 u_5 u_6))

def gl_implication7298 {α : Type u} (u_1 : α) (u_2 : GLTernaryRelation α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) : Prop :=
  (∀ (x_1 : α), ((u_2 u_1 u_1 x_1) → ((gl_preorder u_3 u_4 x_1 u_5) → (gl_sqLe u_3 u_4 u_2 u_1 u_5))))

def gl_interval {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLSet α) : Prop :=
  (((((gl_implication41 u_5 u_1 u_2 u_3) ∧ (gl_implication42 u_5 u_1 u_2 u_4)) ∧ (gl_implication43 u_1 u_2 u_3 u_4 u_5)) ∧ (u_1 u_3)) ∧ (u_1 u_4))

def gl_lcm {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) : Prop :=
  ((((gl_preorder u_1 u_3 u_5 u_7) ∧ (gl_preorder u_1 u_3 u_6 u_7)) ∧ (gl_preorder u_1 u_2 u_4 u_7)) ∧ (gl_implication7118 u_1 u_3 u_5 u_6 u_2 u_4 u_7))

def gl_limitSequence {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : GLBinaryRelation α) (u_5 : GLBinaryRelation α) : Prop :=
  (((gl_implication74 u_5 u_1 u_2 u_3) ∧ (gl_implication75 u_5 u_4)) ∧ (gl_implication76 u_1 u_2 u_3 u_4 u_5))

def gl_limitSet {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLSet α) (u_4 : α) (u_5 : GLSet α) : Prop :=
  (((gl_subset u_5 u_3) ∧ (gl_implication42 u_5 u_1 u_2 u_4)) ∧ (gl_implication79 u_3 u_1 u_2 u_4 u_5))

def gl_minimum {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLSet α) (u_4 : α) : Prop :=
  ((u_3 u_4) ∧ (gl_implication41 u_3 u_1 u_2 u_4))

def gl_odd {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_and30 u_1 u_3 u_4 x_1 u_5 u_2)))))

def gl_or15 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) : Prop :=
  ((u_1 = u_2) ∨ (gl_strictOrder u_3 u_4 u_1 u_2))

def gl_or16 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (gl_strictOrder u_1 u_5 u_4 u_3))

def gl_or19 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (gl_strictOrder u_1 u_2 u_5 u_6))

def gl_prime {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_5 u_6) ∧ (gl_implication6617 u_1 u_3 u_6 u_4))

def gl_NaturalNumbers {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : GLTernaryRelation α) : Prop :=
  ((((((((((((((u_1 u_2) ∧ (gl_fXY u_3 u_1 u_1)) ∧ (gl_implication9 u_1 u_2 u_3)) ∧ (gl_implication10 u_1 u_3)) ∧ (gl_fXYZ u_4 u_1 u_1 u_1)) ∧ (gl_implication21 u_1 u_2 u_4)) ∧ (gl_implication22 u_1 u_2 u_4)) ∧ (gl_implication23 u_1 u_3 u_4)) ∧ (gl_implication24 u_1 u_3 u_4)) ∧ (gl_fXYZ u_5 u_1 u_1 u_1)) ∧ (gl_implication25 u_1 u_2 u_5)) ∧ (gl_implication26 u_2 u_1 u_5)) ∧ (gl_implication27 u_1 u_3 u_5 u_4)) ∧ (gl_implication28 u_1 u_3 u_5 u_4))

def gl_appendToSequence {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLBinaryRelation α) : Prop :=
  ((gl_implication6546 u_4 u_3 u_1 u_2) ∧ (gl_implication6547 u_3 u_1 u_2 u_4))

def gl_existence10 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLSet α) (u_4 : α) (u_5 : α) : Prop :=
  (¬ (∀ (x_1 : GLSet α), ((gl_limitSet u_1 u_2 u_3 u_4 x_1) → (¬ (¬ (gl_interval u_1 u_2 u_4 u_5 x_1))))))

def gl_existence15 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLTernaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_and26 u_2 u_3 x_1 u_4 u_5 u_6 u_7 u_1)))))

def gl_existence19 {α : Type u} (u_1 : α) (u_2 : GLSet α) (u_3 : GLTernaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLSet α), ((gl_EnumerationSet1 u_1 x_1) → (¬ (gl_interval u_2 u_3 u_1 u_1 x_1)))))

def gl_existence2 {α : Type u} (u_1 : GLSet α) (u_2 : GLSet α) (u_3 : α) (u_4 : GLBinaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLTernaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_fXY x_1 u_1 u_2) → (¬ (gl_and0 u_3 u_4 x_1 u_5 u_6 u_1 u_7 u_8)))))

def gl_existence21 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) : Prop :=
  (¬ (∀ (x_1 : GLSet α), ((gl_addToSet u_1 u_2 x_1) → (¬ (gl_interval u_3 u_4 u_5 u_2 x_1)))))

def gl_existence29 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_bezEq u_1 u_2 u_3 u_4 u_5 u_6 u_7 x_1)))))

def gl_existence30 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : GLSet α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_3 u_1 u_2 x_1) → (¬ (gl_bezEq u_4 u_5 u_3 u_6 u_7 u_8 u_9 x_1)))))

def gl_existence32 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : GLSet α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_3 u_1 u_2 x_1) → (¬ (gl_bezEq u_4 u_3 u_5 u_6 u_7 u_8 u_9 x_1)))))

def gl_existence33 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : GLSet α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_3 u_1 u_2 x_1) → (¬ (gl_bezEq u_4 u_3 u_5 u_6 u_7 x_1 u_8 u_9)))))

def gl_existence34 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : GLSet α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_3 u_1 u_2 x_1) → (¬ (gl_bezEq u_4 u_3 u_5 u_2 u_6 x_1 u_7 u_8)))))

def gl_existence39 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_gcd u_1 u_2 u_3 u_4 u_5 x_1)))))

def gl_existence47 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLTernaryRelation α) (u_8 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_3 u_1 u_2 x_1) → (¬ (gl_existence46 u_1 u_4 u_3 u_5 u_6 u_7 x_1 u_8)))))

def gl_existence50 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_prime u_1 u_2 u_3 u_4 u_5 x_1) → (¬ (gl_strictOrder u_1 u_2 u_6 x_1)))))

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

def gl_implication6555 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((u_1 x_2) → ((u_4 u_2 u_3 x_1) → ((u_4 u_5 u_6 x_2) → ((u_8 x_2 u_7 x_1) → (gl_bezEq u_1 u_8 u_4 u_7 u_2 u_3 u_5 u_6))))))))

def gl_implication6568 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((u_1 x_2) → (∀ (x_3 : α), ((u_3 u_2 x_3 x_1) → (∀ (x_4 : α), ((u_3 u_4 x_4 x_2) → ((u_6 x_2 u_5 x_1) → (gl_bezEq u_1 u_6 u_3 u_5 u_2 x_3 u_4 x_4))))))))))

def gl_implication6572 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLSet α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_minimum u_1 u_2 u_3 x_1))))

def gl_implication6618 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) (u_6 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) → ((gl_implication6617 u_1 u_5 u_4 u_6) → (gl_prime u_1 u_2 u_5 u_6 u_3 u_4)))

def gl_implication7083 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((u_1 x_2) → (∀ (x_3 : α), ((u_3 u_2 x_3 x_1) → (∀ (x_4 : α), ((u_3 u_4 x_4 x_2) → (∀ (x_5 : α), ((u_5 x_2 x_5 x_1) → (gl_bezEq u_1 u_5 u_3 x_5 u_2 x_3 u_4 x_4)))))))))))

def gl_implication7114 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : GLTernaryRelation α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) → ((gl_preorder u_1 u_2 u_3 u_5) → ((gl_implication7113 u_1 u_2 u_4 u_5 u_6 u_3) → (gl_gcd u_1 u_6 u_2 u_4 u_5 u_3))))

def gl_implication7288 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → ((gl_even u_1 u_2 u_3 x_1) → ((u_5 x_1 u_4) → (gl_odd u_1 u_5 u_2 u_3 u_4)))))

def gl_implication8 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLSet α) (u_3 : GLSet α) : Prop :=
  ((gl_implication0 u_1 u_2) → ((gl_implication1 u_1 u_3) → ((gl_implication6 u_2 u_3 u_1) → ((gl_implication7 u_2 u_1) → (gl_fXY u_1 u_2 u_3)))))

def gl_or14 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  ((gl_bezEq u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8) ∨ (gl_bezEq u_1 u_2 u_3 u_4 u_7 u_8 u_5 u_6))

def gl_or26 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) : Prop :=
  ((gl_even u_1 u_2 u_3 u_4) ∨ (gl_odd u_1 u_5 u_2 u_3 u_4))

def gl_primeFactor {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) : Prop :=
  ((gl_prime u_1 u_2 u_3 u_4 u_5 u_6) ∧ (gl_preorder u_1 u_3 u_6 u_7))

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
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_or14 u_1 u_2 u_3 u_4 u_5 u_6 u_7 x_1)))))

def gl_existence20 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_EnumerationRelationSet1 u_1 u_2 x_1) → (¬ (gl_sequence u_3 u_4 u_1 u_1 x_1)))))

def gl_existence23 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : GLBinaryRelation α) (u_5 : α) (u_6 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_limitSequence u_1 u_2 u_3 u_4 x_1) → (¬ (gl_appendToSequence u_5 u_6 x_1 u_4)))))

def gl_existence24 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLSet α) (u_5 : GLTernaryRelation α) (u_6 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_appendToSequence u_1 u_2 u_3 x_1) → (¬ (gl_sequence u_4 u_5 u_6 u_1 x_1)))))

def gl_existence25 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) : Prop :=
  (¬ (∀ (x_1 : GLSet α), ((gl_divisorSet u_1 u_2 u_3 u_4 u_5 x_1) → (¬ (gl_hasMinimum u_1 u_2 x_1)))))

def gl_existence31 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : GLSet α) (u_6 : GLTernaryRelation α) (u_7 : α) (u_8 : α) (u_9 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_3 u_1 u_2 x_1) → (¬ (gl_existence30 u_4 u_2 u_3 u_5 u_6 u_7 u_8 x_1 u_9)))))

def gl_existence35 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : GLTernaryRelation α) (u_7 : GLSet α) (u_8 : α) (u_9 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_3 u_1 u_2 x_1) → (¬ (gl_existence34 u_4 u_5 u_6 u_7 u_3 u_8 u_9 x_1)))))

def gl_existence48 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLTernaryRelation α) (u_8 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_3 u_1 u_2 x_1) → (¬ (gl_existence47 u_4 u_5 u_3 u_2 u_6 x_1 u_7 u_8)))))

def gl_existence55 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_primeFactor u_1 u_2 u_3 u_4 u_5 x_1 u_6)))))

def gl_existence56 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_primeFactor u_1 u_2 u_3 u_4 u_5 x_1 u_6) → (¬ (gl_sqLe u_1 u_2 u_3 x_1 u_6)))))

def gl_factSeq {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) : Prop :=
  (((gl_sequence u_1 u_3 u_4 u_6 u_7) ∧ (u_7 u_4 u_5)) ∧ (gl_implication7237 u_7 u_1 u_2))

def gl_fold {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : GLBinaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  (¬ (∀ (x_1 : GLSet α), ((gl_interval u_1 u_3 u_6 u_7 x_1) → (¬ (gl_existence2 x_1 u_1 u_6 u_5 u_7 u_8 u_2 u_4)))))

def gl_implication47 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : GLSet α), ((gl_interval u_1 u_2 u_3 u_4 x_1) → ((gl_fXY u_5 x_1 u_1) → (gl_sequence u_1 u_2 u_3 u_4 u_5))))

def gl_implication49 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : GLSet α), ((gl_interval u_1 u_2 u_3 u_4 x_1) → ((gl_implication0 u_5 x_1) → ((gl_implication1 u_5 u_1) → ((gl_implication6 x_1 u_1 u_5) → ((gl_implication7 x_1 u_5) → (gl_sequence u_1 u_2 u_3 u_4 u_5)))))))

def gl_implication62 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLSet α) (u_3 : GLSet α) (u_4 : α) (u_5 : GLBinaryRelation α) (u_6 : α) (u_7 : α) (u_8 : GLBinaryRelation α) (u_9 : GLTernaryRelation α) : Prop :=
  ((gl_fXY u_1 u_2 u_3) → ((gl_and0 u_4 u_5 u_1 u_6 u_7 u_2 u_8 u_9) → (gl_existence2 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9)))

def gl_implication6548 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLBinaryRelation α) (u_3 : α) (u_4 : α) : Prop :=
  ((gl_implication6546 u_1 u_2 u_3 u_4) → ((gl_implication6547 u_2 u_3 u_4 u_1) → (gl_appendToSequence u_3 u_4 u_2 u_1)))

def gl_implication6566 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((gl_bezEq u_1 u_2 u_3 u_4 u_5 x_1 u_6 x_2) → (gl_or14 u_1 u_2 u_3 u_4 u_5 x_1 u_6 x_2)))

def gl_implication6567 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((gl_bezEq u_1 u_2 u_3 u_4 u_5 x_1 u_6 x_2) → (gl_or14 u_1 u_2 u_3 u_4 u_6 x_2 u_5 x_1)))

def gl_implication6576 {α : Type u} (u_1 : GLSet α) (u_2 : GLSet α) (u_3 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → ((u_2 x_1) → ((gl_implication41 u_2 u_1 u_3 x_1) → (gl_hasMinimum u_1 u_3 u_2)))))

def gl_implication7081 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) : Prop :=
  (∀ (x_1 : α) (x_2 : α) (x_3 : α), ((gl_bezEq u_1 u_2 u_3 x_1 u_4 x_2 u_5 x_3) → (gl_or14 u_1 u_2 u_3 x_1 u_4 x_2 u_5 x_3)))

def gl_implication7164 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : GLSet α) (u_5 : α) (u_6 : α) (u_7 : GLTernaryRelation α) (u_8 : α) (u_9 : α) : Prop :=
  (∀ (x_1 : α), ((u_3 u_1 u_2 x_1) → (∀ (x_2 : α), ((u_4 x_2) → (∀ (x_3 : α), ((u_4 x_3) → ((u_7 u_5 u_6 x_2) → ((u_7 u_8 x_1 x_3) → ((u_3 x_3 u_9 x_2) → (gl_existence32 u_1 u_2 u_3 u_4 u_7 u_9 u_5 u_6 u_8))))))))))

def gl_implication7169 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : GLSet α) (u_5 : α) (u_6 : GLTernaryRelation α) (u_7 : α) (u_8 : α) (u_9 : α) : Prop :=
  (∀ (x_1 : α), ((u_3 u_1 u_2 x_1) → (∀ (x_2 : α), ((u_4 x_2) → (∀ (x_3 : α), ((u_4 x_3) → ((u_6 u_5 x_1 x_2) → ((u_6 u_7 u_8 x_3) → ((u_3 x_3 u_9 x_2) → (gl_existence33 u_1 u_2 u_3 u_4 u_6 u_9 u_5 u_7 u_8))))))))))

def gl_implication7174 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : GLSet α) (u_5 : α) (u_6 : GLTernaryRelation α) (u_7 : α) (u_8 : α) : Prop :=
  (∀ (x_1 : α), ((u_3 u_1 u_2 x_1) → (∀ (x_2 : α), ((u_4 x_2) → (∀ (x_3 : α), ((u_4 x_3) → ((u_6 u_5 x_1 x_2) → ((u_6 u_7 u_8 x_3) → ((u_3 x_3 u_2 x_2) → (gl_existence34 u_1 u_2 u_3 u_4 u_6 u_5 u_7 u_8))))))))))

def gl_implication7191 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → ((gl_gcd u_1 u_2 u_3 u_4 u_5 x_1) → (gl_existence39 u_1 u_2 u_3 u_4 u_5))))

def gl_implication7367 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (∀ (x_1 : α), ((gl_prime u_1 u_2 u_3 u_4 u_5 x_1) → ((gl_strictOrder u_1 u_2 u_6 x_1) → (gl_existence50 u_1 u_2 u_3 u_4 u_5 u_6))))

def gl_linSol {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_existence29 u_1 u_2 u_3 u_4 u_5 x_1 u_6)))))

def gl_powSeq {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : GLBinaryRelation α) : Prop :=
  ((((gl_sequence u_1 u_3 u_4 u_7 u_8) ∧ (u_1 u_6)) ∧ (u_8 u_4 u_5)) ∧ (gl_implication7251 u_8 u_1 u_2 u_6))

def gl_remainder {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_existence15 u_1 x_1 u_5 u_3 u_6 u_4 u_2)))))

def gl_bez1 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_existence14 u_1 u_2 u_3 u_4 u_5 x_1 u_6)))))

def gl_existence16 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_remainder u_1 u_2 u_3 u_4 u_5 x_1)))))

def gl_existence22 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLBinaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : GLTernaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_EnumerationRelationSet1 u_1 u_2 x_1) → (¬ (gl_fold u_3 u_4 u_5 u_6 x_1 u_1 u_1 u_2)))))

def gl_existence26 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLSet α) (u_5 : GLBinaryRelation α) (u_6 : GLTernaryRelation α) (u_7 : GLTernaryRelation α) (u_8 : α) (u_9 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_appendToSequence u_1 u_2 u_3 x_1) → (¬ (gl_fold u_4 u_5 u_6 u_7 x_1 u_8 u_1 u_9)))))

def gl_existence36 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : GLTernaryRelation α) (u_7 : GLSet α) (u_8 : α) (u_9 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_3 u_1 u_2 x_1) → (¬ (gl_existence35 u_1 u_4 u_3 x_1 u_5 u_6 u_7 u_8 u_9)))))

def gl_existence41 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : GLBinaryRelation α) (u_6 : α) (u_7 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_fold u_1 u_2 u_3 u_4 u_5 u_6 u_7 x_1)))))

def gl_existence49 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : GLTernaryRelation α) (u_7 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_3 u_1 u_2 x_1) → (¬ (gl_existence48 u_1 u_4 u_3 u_5 u_2 x_1 u_6 u_7)))))

def gl_existence57 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : GLBinaryRelation α) (u_5 : GLBinaryRelation α) (u_6 : GLTernaryRelation α) (u_7 : α) (u_8 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_limitSequence u_1 u_2 u_3 u_4 x_1) → (¬ (gl_fold u_1 u_5 u_2 u_6 x_1 u_7 u_3 u_8)))))

def gl_existence58 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : GLBinaryRelation α) (u_5 : GLBinaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_limitSequence u_1 u_2 u_3 u_4 x_1) → (¬ (gl_powSeq u_1 u_5 u_2 u_6 u_7 u_8 u_3 x_1)))))

def gl_existence59 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : GLBinaryRelation α) (u_5 : GLBinaryRelation α) (u_6 : α) (u_7 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_limitSequence u_1 u_2 u_3 u_4 x_1) → (¬ (gl_factSeq u_1 u_5 u_2 u_6 u_7 u_3 x_1)))))

def gl_existence60 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLSet α) (u_5 : GLBinaryRelation α) (u_6 : GLTernaryRelation α) (u_7 : α) (u_8 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_appendToSequence u_1 u_2 u_3 x_1) → (¬ (gl_powSeq u_4 u_5 u_6 u_7 u_8 u_2 u_1 x_1)))))

def gl_existence61 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLSet α) (u_4 : GLBinaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_appendToSequence u_1 u_1 u_2 x_1) → (¬ (gl_factSeq u_3 u_4 u_5 u_6 u_7 u_1 x_1)))))

def gl_factorial {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_factSeq u_1 u_3 u_4 u_2 u_6 u_7 x_1) → (¬ (gl_fold u_1 u_3 u_4 u_5 x_1 u_2 u_7 u_8)))))

def gl_implication33 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : GLBinaryRelation α) : Prop :=
  ((gl_NaturalNumbers u_1 u_2 u_3 u_4 u_5) → ((u_3 u_2 u_6) → ((u_3 u_6 u_7) → ((gl_identity u_1 u_8) → (gl_AnchorGauss u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8)))))

def gl_implication36 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : α) : Prop :=
  ((gl_NaturalNumbers u_1 u_2 u_3 u_4 u_5) → ((u_3 u_2 u_6) → (gl_AnchorPeano u_1 u_2 u_3 u_4 u_5 u_6)))

def gl_implication66 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLSet α) (u_6 : GLBinaryRelation α) (u_7 : α) (u_8 : GLBinaryRelation α) (u_9 : GLTernaryRelation α) : Prop :=
  ((gl_interval u_1 u_2 u_3 u_4 u_5) → ((gl_existence2 u_5 u_1 u_3 u_6 u_4 u_7 u_8 u_9) → (gl_fold u_1 u_8 u_2 u_9 u_6 u_3 u_4 u_7)))

def gl_implication67 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : GLSet α), ((gl_interval u_1 u_2 u_3 u_4 x_1) → (∀ (x_2 : GLBinaryRelation α), ((gl_fXY x_2 x_1 u_1) → ((gl_implication58 u_3 u_5 x_2) → ((x_2 u_4 u_6) → ((gl_implication59 x_1 u_7 x_2 u_5 u_8) → (gl_fold u_1 u_7 u_2 u_8 u_5 u_3 u_4 u_6))))))))

def gl_implication7134 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((u_1 x_2) → ((gl_bezEq u_1 u_2 u_3 u_4 u_5 x_1 u_6 x_2) → (gl_linSol u_1 u_2 u_3 u_4 u_5 u_6))))))

def gl_implication7159 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : GLSet α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_3 u_1 u_2 x_1) → (∀ (x_2 : α), ((u_3 u_4 u_2 x_2) → (∀ (x_3 : α), ((u_5 x_3) → (∀ (x_4 : α), ((u_5 x_4) → ((u_3 u_6 x_1 x_3) → ((u_3 u_7 x_2 x_4) → ((u_9 x_4 u_8 x_3) → (gl_existence31 u_1 u_2 u_3 u_4 u_5 u_9 u_8 u_6 u_7))))))))))))

def gl_implication7238 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) (u_6 : α) (u_7 : GLBinaryRelation α) : Prop :=
  ((gl_sequence u_1 u_2 u_3 u_4 u_5) → ((u_5 u_3 u_6) → ((gl_implication7237 u_5 u_1 u_7) → (gl_factSeq u_1 u_7 u_2 u_3 u_6 u_4 u_5))))

def gl_implication7242 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLTernaryRelation α) (u_8 : α) : Prop :=
  (∀ (x_1 : GLBinaryRelation α), ((gl_factSeq u_1 u_2 u_3 u_4 u_5 u_6 x_1) → (¬ (gl_fold u_1 u_2 u_3 u_7 x_1 u_4 u_6 u_8))))

def gl_implication7252 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) (u_6 : α) (u_7 : α) (u_8 : GLBinaryRelation α) : Prop :=
  ((gl_sequence u_1 u_2 u_3 u_4 u_5) → ((u_1 u_6) → ((u_5 u_3 u_7) → ((gl_implication7251 u_5 u_1 u_8 u_6) → (gl_powSeq u_1 u_8 u_2 u_3 u_7 u_6 u_4 u_5)))))

def gl_implication7255 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : GLTernaryRelation α) (u_9 : α) : Prop :=
  (∀ (x_1 : GLBinaryRelation α), ((gl_powSeq u_1 u_2 u_3 u_4 u_5 u_6 u_7 x_1) → (¬ (gl_fold u_1 u_2 u_3 u_8 x_1 u_4 u_7 u_9))))

def gl_implication7414 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → ((gl_prime u_1 u_2 u_3 u_4 u_5 x_1) → ((gl_preorder u_1 u_3 x_1 u_6) → (gl_existence55 u_1 u_2 u_3 u_4 u_5 u_6)))))

def gl_implication7426 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (∀ (x_1 : α), ((gl_prime u_1 u_2 u_3 u_4 u_5 x_1) → ((gl_preorder u_1 u_3 x_1 u_6) → ((gl_sqLe u_1 u_2 u_3 x_1 u_6) → (gl_existence56 u_1 u_2 u_3 u_4 u_5 u_6)))))

def gl_or27 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((gl_prime u_1 u_2 u_3 u_4 u_5 u_6) ∨ (gl_existence56 u_1 u_2 u_3 u_4 u_5 u_6))

def gl_power {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_powSeq u_1 u_3 u_4 u_2 u_6 u_7 u_8 x_1) → (¬ (gl_fold u_1 u_3 u_4 u_5 x_1 u_2 u_8 u_9)))))

def gl_primeFactorSeq {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLBinaryRelation α) (u_10 : α) : Prop :=
  ((((gl_sequence u_1 u_3 u_5 u_8 u_9) ∧ (gl_primeseq u_1 u_3 u_4 u_6 u_7 u_9)) ∧ (gl_ordered u_1 u_3 u_9)) ∧ (gl_fold u_1 u_2 u_3 u_4 u_9 u_5 u_8 u_10))

def gl_bezCd {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((gl_cd u_1 u_3 u_4 u_5 u_6) ∧ (gl_bez1 u_1 u_2 u_3 u_4 u_5 u_6))

def gl_existence17 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) (u_6 : GLTernaryRelation α) (u_7 : α) (u_8 : α) (u_9 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_sequence u_1 u_2 u_3 u_4 x_1) → (¬ (gl_primeFactorSeq u_1 u_5 u_2 u_6 u_3 u_7 u_8 u_4 x_1 u_9)))))

def gl_existence40 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_power u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (u_3 x_1 u_9)))))

def gl_existence42 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : α) (u_10 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_power u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (gl_power u_1 u_2 u_3 u_4 u_5 u_6 x_1 u_9 u_10)))))

def gl_existence43 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_power u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (u_5 x_1 u_7 u_9)))))

def gl_existence52 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_factorial u_1 u_2 u_3 u_4 u_5 u_6 u_7 x_1)))))

def gl_existence53 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_power u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1)))))

def gl_existence54 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_power u_1 u_2 u_3 u_4 u_5 u_6 u_7 x_1 u_8)))))

def gl_implication6565 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((u_1 x_2) → ((gl_or14 u_1 u_2 u_3 u_4 u_5 x_1 u_6 x_2) → (gl_bez1 u_1 u_2 u_3 u_4 u_5 u_6))))))

def gl_implication6620 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) (u_6 : GLTernaryRelation α) (u_7 : α) (u_8 : α) (u_9 : GLBinaryRelation α) (u_10 : α) : Prop :=
  ((gl_sequence u_1 u_2 u_3 u_4 u_5) → ((gl_primeseq u_1 u_2 u_6 u_7 u_8 u_5) → ((gl_ordered u_1 u_2 u_5) → ((gl_fold u_1 u_9 u_2 u_6 u_5 u_3 u_4 u_10) → (gl_primeFactorSeq u_1 u_9 u_2 u_6 u_3 u_7 u_8 u_4 u_5 u_10)))))

def gl_implication6785 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((u_1 x_2) → (∀ (x_3 : α), ((u_1 x_3) → ((u_3 x_2 u_2 x_3) → ((u_5 x_3 x_1 u_4) → ((gl_strictOrder u_1 u_5 x_1 u_2) → (gl_existence16 u_1 u_5 u_3 u_4 u_2))))))))))

def gl_implication6786 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((u_1 x_2) → (∀ (x_3 : α), ((u_1 x_3) → ((u_3 x_2 u_2 x_3) → ((u_5 x_3 x_1 u_4) → ((gl_preorder u_1 u_5 x_1 u_2) → ((¬ (x_1 = u_2)) → (gl_existence16 u_1 u_5 u_3 u_4 u_2)))))))))))

def gl_implication7181 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : GLTernaryRelation α) (u_7 : GLSet α) (u_8 : α) (u_9 : α) : Prop :=
  (∀ (x_1 : α), ((u_3 u_1 u_2 x_1) → (∀ (x_2 : α), ((u_3 u_1 u_4 x_2) → (∀ (x_3 : α), ((u_6 x_1 u_5 x_3) → ((gl_bezEq u_7 u_6 u_3 u_5 u_8 x_3 u_9 x_2) → (gl_existence36 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9))))))))

def gl_implication7246 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : GLBinaryRelation α), ((gl_factSeq u_1 u_2 u_3 u_4 u_5 u_6 x_1) → (∀ (x_2 : GLSet α), ((gl_interval u_1 u_3 u_4 u_6 x_2) → (∀ (x_3 : GLBinaryRelation α), ((gl_fXY x_3 x_2 u_1) → ((gl_implication58 u_4 x_1 x_3) → ((x_3 u_6 u_7) → ((gl_implication59 x_2 u_2 x_3 x_1 u_8) → (gl_factorial u_1 u_4 u_2 u_3 u_8 u_5 u_6 u_7))))))))))

def gl_implication7247 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) (u_7 : GLTernaryRelation α) (u_8 : α) : Prop :=
  (∀ (x_1 : GLBinaryRelation α), ((gl_sequence u_1 u_2 u_3 u_4 x_1) → ((x_1 u_3 u_5) → ((gl_implication7237 x_1 u_1 u_6) → ((gl_fold u_1 u_6 u_2 u_7 x_1 u_3 u_4 u_8) → (gl_factorial u_1 u_3 u_6 u_2 u_7 u_5 u_4 u_8))))))

def gl_implication7259 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : GLBinaryRelation α), ((gl_powSeq u_1 u_2 u_3 u_4 u_5 u_6 u_7 x_1) → (∀ (x_2 : GLSet α), ((gl_interval u_1 u_3 u_4 u_7 x_2) → (∀ (x_3 : GLBinaryRelation α), ((gl_fXY x_3 x_2 u_1) → ((gl_implication58 u_4 x_1 x_3) → ((x_3 u_7 u_8) → ((gl_implication59 x_2 u_2 x_3 x_1 u_9) → (gl_power u_1 u_4 u_2 u_3 u_9 u_5 u_6 u_7 u_8))))))))))

def gl_implication7318 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) (u_6 : GLBinaryRelation α) (u_7 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : GLSet α), ((gl_interval u_1 u_2 u_3 u_4 x_2) → (∀ (x_3 : GLBinaryRelation α), ((gl_fXY x_3 x_2 u_1) → ((gl_implication58 u_3 u_5 x_3) → ((x_3 u_4 x_1) → ((gl_implication59 x_2 u_6 x_3 u_5 u_7) → (gl_existence41 u_1 u_6 u_2 u_7 u_5 u_3 u_4))))))))))

def gl_implication7364 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : GLTernaryRelation α) (u_7 : α) : Prop :=
  (∀ (x_1 : α), ((u_3 u_1 u_2 x_1) → (∀ (x_2 : α), ((u_3 u_1 u_4 x_2) → (∀ (x_3 : α), ((u_3 u_5 u_2 x_3) → (∀ (x_4 : α), ((u_3 u_5 u_4 x_4) → (∀ (x_5 : α), ((u_6 x_1 x_2 x_5) → (∀ (x_6 : α), ((u_6 x_3 x_4 x_6) → ((u_6 u_7 x_6 x_5) → (gl_existence49 u_1 u_2 u_3 u_4 u_5 u_6 u_7))))))))))))))

def gl_implication7403 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  (∀ (x_1 : α), ((gl_power u_1 u_2 u_3 u_4 u_5 u_6 u_7 x_1 u_8) → (¬ (u_1 x_1))))

def gl_bezGcd {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_cd u_1 u_3 x_1 u_4 u_5) → (¬ (gl_bezCd u_1 u_2 u_3 x_1 u_4 u_5)))))

def gl_existence18 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : GLBinaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_existence17 u_1 u_2 u_3 x_1 u_4 u_5 u_6 u_7 u_8)))))

def gl_fermat {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_power u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (gl_existence40 u_1 u_2 u_3 u_4 u_5 u_6 u_7 x_1 u_9)))))

def gl_implication7265 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : α) (u_10 : α) : Prop :=
  ((gl_power u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9) → ((u_3 u_9 u_10) → (gl_existence40 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_10)))

def gl_implication7321 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : α) (u_10 : α) : Prop :=
  (∀ (x_1 : α), ((gl_power u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → ((gl_power u_1 u_2 u_3 u_4 u_5 u_6 x_1 u_9 u_10) → (gl_existence42 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9 u_10))))

def gl_implication7342 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : GLTernaryRelation α) (u_9 : α) : Prop :=
  (∀ (x_1 : GLBinaryRelation α), ((gl_powSeq u_1 u_2 u_3 u_4 u_5 u_6 u_7 x_1) → (∀ (x_2 : α), ((gl_fold u_1 u_2 u_3 u_8 x_1 u_4 u_7 x_2) → ((u_8 x_2 u_6 u_9) → (gl_existence43 u_1 u_4 u_2 u_3 u_8 u_5 u_6 u_7 u_9))))))

def gl_implication7388 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → ((gl_factorial u_1 u_2 u_3 u_4 u_5 u_6 u_7 x_1) → (gl_existence52 u_1 u_2 u_3 u_4 u_5 u_6 u_7))))

def gl_implication7396 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → ((gl_power u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (gl_existence53 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8))))

def gl_implication7398 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : GLBinaryRelation α), ((gl_powSeq u_1 u_2 u_3 u_4 u_5 u_6 u_7 x_2) → ((gl_fold u_1 u_2 u_3 u_8 x_2 u_4 u_7 x_1) → (gl_existence53 u_1 u_4 u_2 u_3 u_8 u_5 u_6 u_7))))))

def gl_implication7404 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → ((gl_power u_1 u_2 u_3 u_4 u_5 u_6 u_7 x_1 u_8) → (gl_existence54 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8))))

def gl_implication6803 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : GLBinaryRelation α), ((gl_sequence u_1 u_2 u_3 x_1 x_2) → ((gl_primeseq u_1 u_2 u_4 u_5 u_6 x_2) → ((gl_ordered u_1 u_2 x_2) → ((gl_fold u_1 u_7 u_2 u_4 x_2 u_3 x_1 u_8) → (gl_existence18 u_1 u_2 u_3 u_7 u_4 u_5 u_6 u_8))))))))

def gl_implication7080 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α), ((gl_cd u_1 u_2 x_1 u_3 u_4) → (∀ (x_2 : α), ((u_1 x_2) → (∀ (x_3 : α), ((u_1 x_3) → ((gl_or14 u_1 u_5 u_2 x_1 u_3 x_2 u_4 x_3) → (gl_bezGcd u_1 u_5 u_2 u_3 u_4))))))))

def gl_implication7093 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α), ((gl_preorder u_1 u_2 x_1 u_3) → ((gl_preorder u_1 u_2 x_1 u_4) → ((gl_bez1 u_1 u_5 u_2 x_1 u_3 u_4) → (gl_bezGcd u_1 u_5 u_2 u_3 u_4)))))

def gl_implication7094 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α), ((gl_preorder u_1 u_2 x_1 u_3) → ((gl_preorder u_1 u_2 x_1 u_4) → (∀ (x_2 : α), ((u_1 x_2) → (∀ (x_3 : α), ((u_1 x_3) → ((gl_or14 u_1 u_5 u_2 x_1 u_3 x_2 u_4 x_3) → (gl_bezGcd u_1 u_5 u_2 u_3 u_4)))))))))

def gl_implication7271 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : α) (u_10 : α) : Prop :=
  ((gl_power u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9) → ((gl_existence40 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_9 u_10) → (gl_fermat u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_10)))

def gl_implication7377 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) (u_6 : GLTernaryRelation α) (u_7 : α) (u_8 : α) (u_9 : α) : Prop :=
  (∀ (x_1 : α), ((gl_strictOrder u_1 u_2 x_1 u_3) → (∀ (x_2 : α), ((gl_fermat u_1 u_4 u_5 u_2 u_6 u_7 u_8 x_1 x_2) → (¬ (gl_preorder u_1 u_6 u_9 x_2))))))

def gl_existence51 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_primeFactor u_1 u_2 u_3 u_4 u_5 x_1 u_6) → (¬ (gl_implication7377 u_1 u_2 u_7 u_8 u_9 u_3 u_4 u_5 x_1)))))

def gl_implication7378 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((gl_primeFactor u_1 u_2 u_3 u_4 u_5 x_1 u_6) → ((gl_implication7377 u_1 u_2 u_7 u_8 u_9 u_3 u_4 u_5 x_1) → (gl_existence51 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9))))

end GLExport
