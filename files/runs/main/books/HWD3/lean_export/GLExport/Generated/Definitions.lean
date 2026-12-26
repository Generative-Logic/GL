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

def gl_and30 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) : Prop :=
  (((u_1 = u_2) ∧ (u_3 = u_2)) ∧ (u_4 = u_2))

def gl_and31 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  (((u_1 = u_2) ∧ (u_3 = u_4)) ∧ (u_5 = u_2))

def gl_and33 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  (((((((u_1 = u_2) ∧ (u_3 = u_2)) ∧ (u_4 = u_2)) ∧ (u_5 = u_2)) ∧ (u_6 = u_2)) ∧ (u_7 = u_2)) ∧ (u_8 = u_2))

def gl_and34 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : α) : Prop :=
  (((((((u_1 = u_2) ∧ (u_3 = u_2)) ∧ (u_4 = u_2)) ∧ (u_5 = u_6)) ∧ (u_7 = u_6)) ∧ (u_8 = u_6)) ∧ (u_9 = u_6))

def gl_and35 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : α) : Prop :=
  (((((((u_1 = u_2) ∧ (u_3 = u_4)) ∧ (u_5 = u_2)) ∧ (u_6 = u_2)) ∧ (u_7 = u_2)) ∧ (u_8 = u_2)) ∧ (u_9 = u_2))

def gl_and36 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : α) : Prop :=
  (((((((u_1 = u_2) ∧ (u_3 = u_4)) ∧ (u_5 = u_2)) ∧ (u_6 = u_4)) ∧ (u_7 = u_4)) ∧ (u_8 = u_4)) ∧ (u_9 = u_4))

def gl_and37 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((((u_1 = u_2) ∧ (u_3 = u_2)) ∧ (u_4 = u_2)) ∧ (u_5 = u_2))

def gl_and38 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((((u_1 = u_2) ∧ (u_3 = u_4)) ∧ (u_5 = u_2)) ∧ (u_6 = u_4))

def gl_and39 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((((u_1 = u_2) ∧ (u_3 = u_2)) ∧ (u_4 = u_2)) ∧ (u_5 = u_6))

def gl_and40 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) : Prop :=
  ((((((u_1 = u_2) ∧ (u_3 = u_2)) ∧ (u_4 = u_2)) ∧ (u_5 = u_2)) ∧ (u_6 = u_2)) ∧ (u_7 = u_2))

def gl_and41 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  ((((((u_1 = u_2) ∧ (u_3 = u_2)) ∧ (u_4 = u_2)) ∧ (u_5 = u_2)) ∧ (u_6 = u_7)) ∧ (u_8 = u_2))

def gl_and42 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  ((((((u_1 = u_2) ∧ (u_3 = u_4)) ∧ (u_5 = u_2)) ∧ (u_6 = u_4)) ∧ (u_7 = u_2)) ∧ (u_8 = u_2))

def gl_and43 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  ((((((u_1 = u_2) ∧ (u_3 = u_2)) ∧ (u_4 = u_2)) ∧ (u_5 = u_6)) ∧ (u_7 = u_6)) ∧ (u_8 = u_6))

def gl_and46 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) : Prop :=
  (((((u_1 = u_2) ∧ (u_3 = u_2)) ∧ (u_4 = u_2)) ∧ (u_5 = u_2)) ∧ (u_6 = u_7))

def gl_and47 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) : Prop :=
  (((((u_1 = u_2) ∧ (u_3 = u_4)) ∧ (u_5 = u_2)) ∧ (u_6 = u_4)) ∧ (u_7 = u_4))

def gl_and48 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (((((u_1 = u_2) ∧ (u_3 = u_2)) ∧ (u_4 = u_2)) ∧ (u_5 = u_2)) ∧ (u_6 = u_2))

def gl_and5 {α : Type u} (u_1 : α) (u_2 : GLSet α) (u_3 : α) : Prop :=
  ((u_2 u_1) ∧ (u_1 = u_3))

def gl_and57 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : α) : Prop :=
  ((((((((u_1 = u_2) ∧ (u_3 = u_2)) ∧ (u_4 = u_2)) ∧ (u_5 = u_2)) ∧ (u_6 = u_2)) ∧ (u_7 = u_2)) ∧ (u_8 = u_2)) ∧ (u_9 = u_2))

def gl_and58 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : α) (u_10 : α) : Prop :=
  ((((((((u_1 = u_2) ∧ (u_3 = u_2)) ∧ (u_4 = u_2)) ∧ (u_5 = u_6)) ∧ (u_7 = u_6)) ∧ (u_8 = u_6)) ∧ (u_9 = u_6)) ∧ (u_10 = u_2))

def gl_and59 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : α) (u_10 : α) : Prop :=
  ((((((((u_1 = u_2) ∧ (u_3 = u_4)) ∧ (u_5 = u_2)) ∧ (u_6 = u_2)) ∧ (u_7 = u_2)) ∧ (u_8 = u_2)) ∧ (u_9 = u_2)) ∧ (u_10 = u_4))

def gl_and60 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : α) (u_10 : α) : Prop :=
  ((((((((u_1 = u_2) ∧ (u_3 = u_4)) ∧ (u_5 = u_4)) ∧ (u_6 = u_4)) ∧ (u_7 = u_2)) ∧ (u_8 = u_4)) ∧ (u_9 = u_4)) ∧ (u_10 = u_2))

def gl_and61 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : α) (u_10 : α) : Prop :=
  ((((((((u_1 = u_2) ∧ (u_3 = u_2)) ∧ (u_4 = u_2)) ∧ (u_5 = u_2)) ∧ (u_6 = u_2)) ∧ (u_7 = u_8)) ∧ (u_9 = u_2)) ∧ (u_10 = u_2))

def gl_coprime {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((u_4 x_1 x_2 u_5) → (∀ (x_3 : α), ((u_4 x_1 x_3 u_6) → (u_3 u_2 x_1)))))))

def gl_dropFrame {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  (((((u_1 u_7 u_5) ∧ (u_1 u_8 u_6)) ∧ (u_2 u_8 u_5 u_3)) ∧ (u_2 u_7 u_6 u_3)) ∧ (u_2 u_5 u_6 u_4))

def gl_exclPair {α : Type u} (u_1 : GLTernaryRelation α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_3 x_1 x_2) → (∀ (x_3 : α), ((u_4 x_1 x_3) → (u_1 x_2 x_3 u_2)))))

def gl_existence0 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (u_3 u_2 x_1)))))

def gl_existence1 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : α) (u_4 : GLTernaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (u_4 u_2 u_3 x_1)))))

def gl_existence30 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) : Prop :=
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

def gl_implication6538 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) : Prop :=
  ((¬ (u_1 = u_2)) → (u_3 u_1))

def gl_implication6539 {α : Type u} (u_1 : α) (u_2 : GLSet α) (u_3 : α) : Prop :=
  ((¬ (u_2 u_1)) → (u_1 = u_3))

def gl_implication69 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLSet α) : Prop :=
  (∀ (x_1 : α), ((u_2 x_1 u_1) → (¬ (u_3 x_1))))

def gl_implication7 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((u_2 x_1 x_2) → (∀ (x_3 : α), ((u_2 x_1 x_3) → (x_2 = x_3)))))))

def gl_implication7061 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_3 u_1 u_2 x_1) → (¬ (u_6 u_4 x_1 u_5))))

def gl_implication7062 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_3 u_1 x_1 u_2) → (¬ (u_6 u_4 u_5 x_1))))

def gl_implication7184 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLBinaryRelation α) (u_3 : α) (u_4 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → (∀ (x_3 : α), ((u_2 x_1 x_3) → (∀ (x_4 : α), ((u_2 x_2 x_4) → (u_4 u_3 x_3 x_4)))))))

def gl_implication75 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → (u_2 x_1 x_2)))

def gl_implication7795 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_3 u_1 u_2 x_1) → (¬ (u_5 x_1 u_4))))

def gl_implication7955 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → (∀ (x_3 : α), ((u_3 x_3 u_2 x_1) → (u_4 x_3 x_2)))))

def gl_implication7995 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : α) (u_4 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_2 u_1 x_1) → (∀ (x_2 : α), ((u_4 u_3 x_2) → (x_1 = x_2)))))

def gl_implication7996 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_2 u_1 x_1) → (∀ (x_2 : α), ((u_2 u_3 x_2) → (∀ (x_3 : α), ((u_2 u_4 x_3) → (u_5 x_3 x_1 x_2)))))))

def gl_implication8126 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) : Prop :=
  (∀ (x_1 : α), ((u_3 u_1 u_2 x_1) → (¬ (u_3 u_4 u_5 x_1))))

def gl_implication9 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (¬ (u_3 x_1 u_2))))

def gl_inSequence {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (u_3 x_1 u_2)))))

def gl_mac {α : Type u} (u_1 : GLTernaryRelation α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_4 u_5 x_1) → (¬ (u_1 u_3 x_1 u_6)))))

def gl_onlyValue {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_3 u_1 x_1) → (u_2 = x_1)))

def gl_or1 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) : Prop :=
  ((u_1 = u_2) ∨ (¬ (u_3 = u_4)))

def gl_or12 {α : Type u} (u_1 : α) (u_2 : GLSet α) (u_3 : α) : Prop :=
  ((u_2 u_1) ∨ (u_1 = u_3))

def gl_or4 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) : Prop :=
  ((u_1 = u_2) ∨ (u_1 = u_3))

def gl_preorder {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (u_2 u_3 x_1 u_4)))))

def gl_subset {α : Type u} (u_1 : GLSet α) (u_2 : GLSet α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (u_2 x_1)))

def gl_sumEq {α : Type u} (u_1 : GLTernaryRelation α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 u_2 u_3 x_1) → (¬ (u_1 u_4 u_5 x_1)))))

def gl_sumSucc {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_3 u_4 x_1) → (¬ (u_1 x_1 u_5)))))

def gl_EnumerationRelationSet1 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLBinaryRelation α) : Prop :=
  (((gl_implication6531 u_3 u_1) ∧ (gl_implication6532 u_3 u_2)) ∧ (gl_implication6533 u_1 u_2 u_3))

def gl_EnumerationSet1 {α : Type u} (u_1 : α) (u_2 : GLSet α) : Prop :=
  ((gl_implication6535 u_2 u_1) ∧ (gl_implication6536 u_1 u_2))

def gl_agree {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : GLBinaryRelation α) (u_5 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((gl_preorder u_1 u_2 x_1 u_3) → (∀ (x_2 : α), ((u_4 x_1 x_2) → (u_5 x_1 x_2)))))

def gl_and0 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : α) (u_5 : α) (u_6 : GLSet α) (u_7 : GLBinaryRelation α) (u_8 : GLTernaryRelation α) : Prop :=
  (((gl_implication58 u_1 u_2 u_3) ∧ (u_3 u_4 u_5)) ∧ (gl_implication59 u_6 u_7 u_3 u_2 u_8))

def gl_and12 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∧ (gl_preorder u_1 u_2 u_4 u_5))

def gl_and22 {α : Type u} (u_1 : α) (u_2 : GLSet α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) : Prop :=
  ((u_2 u_1) ∧ (gl_preorder u_3 u_4 u_1 u_5))

def gl_andGate {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((((gl_and30 u_3 u_1 u_4 u_5) ∨ (gl_and31 u_3 u_1 u_4 u_2 u_5)) ∨ (gl_and31 u_4 u_1 u_3 u_2 u_5)) ∨ (gl_and30 u_3 u_2 u_4 u_5))

def gl_bits01 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_3 x_1 x_2) → (gl_or4 x_2 u_1 u_2)))

def gl_carryStep {α : Type u} (u_1 : GLTernaryRelation α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : GLBinaryRelation α) (u_5 : GLBinaryRelation α) (u_6 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_4 x_1 x_2) → (∀ (x_3 : α), ((u_5 x_1 x_3) → (∀ (x_4 : α), ((u_1 x_4 u_3 x_1) → (∀ (x_5 : α), ((u_6 x_4 x_5) → (∀ (x_6 : α), ((u_6 x_1 x_6) → (gl_mac u_1 u_2 x_2 x_3 x_5 x_6)))))))))))

def gl_classCarry {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : GLBinaryRelation α) (u_5 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_4 x_1 x_2) → ((u_1 x_1) → ((gl_preorder u_1 u_2 u_3 x_1) → (u_5 x_1 x_2)))))

def gl_exclClass {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) (u_6 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_5 x_1 x_2) → (∀ (x_3 : α), ((u_6 x_1 x_3) → ((u_1 x_1) → ((gl_preorder u_1 u_2 u_4 x_1) → (u_2 x_2 x_3 u_3)))))))

def gl_exclClassFrom {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_7 x_1 x_2) → (∀ (x_3 : α), ((u_8 x_1 x_3) → ((u_1 x_1) → ((gl_preorder u_1 u_3 u_5 x_1) → ((gl_preorder u_1 u_2 u_6 x_1) → (u_3 x_2 x_3 u_4))))))))

def gl_exclFrom {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_6 x_1 x_2) → (∀ (x_3 : α), ((u_7 x_1 x_3) → ((u_1 x_1) → ((gl_preorder u_1 u_2 u_5 x_1) → (u_3 x_2 x_3 u_4)))))))

def gl_existence13 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLTernaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_and24 u_2 u_3 u_4 u_5 u_6 u_7 x_1 u_8 u_9)))))

def gl_existence49 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_sumSucc u_3 u_4 u_5 u_6 x_1)))))

def gl_existence71 {α : Type u} (u_1 : GLTernaryRelation α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_mac u_1 u_2 u_3 u_4 u_5 x_1) → (¬ (x_1 = u_6)))))

def gl_existence76 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_sumEq u_3 u_4 u_5 u_6 x_1)))))

def gl_identity {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) : Prop :=
  (((gl_implication0 u_2 u_1) ∧ (gl_implication30 u_2)) ∧ (gl_implication31 u_1 u_2))

def gl_implication161 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : GLSet α) : Prop :=
  (∀ (x_1 : α), ((¬ (gl_preorder u_1 u_2 u_3 x_1)) → (¬ (u_4 x_1))))

def gl_implication18 {α : Type u} (u_1 : GLSet α) (u_2 : GLSet α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((u_2 x_2) → (gl_existence1 u_3 x_1 x_2 u_4)))))

def gl_implication19523 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : GLSet α) (u_5 : GLTernaryRelation α) (u_6 : α) : Prop :=
  (∀ (x_1 : α), ((u_3 x_1 u_1 u_2) → (¬ (gl_preorder u_4 u_5 u_6 x_1))))

def gl_implication19937 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLBinaryRelation α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : GLTernaryRelation α) (u_7 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → (∀ (x_3 : α), ((u_2 x_1 x_3) → ((gl_preorder u_3 u_4 u_5 x_1) → (∀ (x_4 : α), ((u_6 x_4 u_5 x_1) → (∀ (x_5 : α), ((u_7 x_4 x_5) → (∀ (x_6 : α), ((u_7 x_1 x_6) → (gl_mac u_6 u_4 x_2 x_3 x_5 x_6))))))))))))

def gl_implication20481 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : α) (u_10 : α) : Prop :=
  ((¬ (gl_and61 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9 u_10)) → ((¬ (gl_and60 u_3 u_8 u_1 u_2 u_4 u_5 u_6 u_7 u_9 u_10)) → ((¬ (gl_and60 u_1 u_2 u_3 u_8 u_6 u_7 u_4 u_9 u_10 u_5)) → ((¬ (gl_and60 u_1 u_8 u_3 u_2 u_4 u_5 u_6 u_7 u_9 u_10)) → ((¬ (gl_and60 u_3 u_2 u_1 u_8 u_6 u_7 u_4 u_9 u_10 u_5)) → ((¬ (gl_and58 u_1 u_8 u_3 u_4 u_6 u_2 u_7 u_9 u_10 u_5)) → ((¬ (gl_and60 u_6 u_2 u_1 u_8 u_3 u_4 u_9 u_5 u_7 u_10)) → (gl_and57 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_9 u_10))))))))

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

def gl_implication6986 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) : Prop :=
  ((u_1 = u_2) → (gl_preorder u_3 u_4 u_5 u_6))

def gl_implication70 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → ((u_3 x_1 u_2) → (gl_inSequence u_1 u_2 u_3))))

def gl_implication7013 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (gl_preorder u_1 u_2 u_3 u_4)) → (u_4 = u_5))

def gl_implication7014 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) : Prop :=
  ((¬ (u_1 = u_2)) → (gl_preorder u_3 u_4 u_5 u_1))

def gl_implication7032 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((¬ (gl_preorder u_1 u_2 u_3 u_4)) → (gl_preorder u_1 u_2 u_5 u_6))

def gl_implication7034 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (gl_preorder u_1 u_2 u_3 u_4)) → (¬ (u_5 = u_3)))

def gl_implication7063 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_3 u_1 u_2 x_1) → ((u_6 u_4 x_1 u_5) → (gl_mac u_6 u_3 u_4 u_1 u_2 u_5))))

def gl_implication7064 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLTernaryRelation α) : Prop :=
  ((u_4 u_1 u_2 u_3) → ((u_7 u_5 u_3 u_6) → (gl_mac u_7 u_4 u_5 u_1 u_2 u_6)))

def gl_implication7065 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) : Prop :=
  (∀ (x_1 : α), ((u_3 u_1 u_2 x_1) → (¬ (gl_mac u_3 u_4 u_5 u_6 u_7 x_1))))

def gl_implication7135 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (gl_and30 u_1 u_2 u_3 u_4)) → ((¬ (gl_and31 u_3 u_2 u_1 u_5 u_4)) → ((¬ (gl_and30 u_1 u_5 u_3 u_4)) → (gl_and31 u_1 u_2 u_3 u_5 u_4))))

def gl_implication7136 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (gl_and30 u_1 u_2 u_3 u_4)) → ((¬ (gl_and31 u_1 u_2 u_3 u_5 u_4)) → ((¬ (gl_and30 u_1 u_5 u_3 u_4)) → (gl_and31 u_3 u_2 u_1 u_5 u_4))))

def gl_implication7137 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (gl_and30 u_1 u_2 u_3 u_4)) → ((¬ (gl_and31 u_1 u_2 u_3 u_5 u_4)) → ((¬ (gl_and31 u_3 u_2 u_1 u_5 u_4)) → (gl_and30 u_1 u_5 u_3 u_4))))

def gl_implication7138 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (gl_and31 u_1 u_2 u_3 u_4 u_5)) → ((¬ (gl_and31 u_3 u_2 u_1 u_4 u_5)) → ((¬ (gl_and31 u_3 u_2 u_5 u_4 u_1)) → (gl_and30 u_3 u_4 u_1 u_5))))

def gl_implication7139 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (gl_and30 u_1 u_2 u_3 u_4)) → ((¬ (gl_and31 u_1 u_5 u_3 u_2 u_4)) → ((¬ (gl_and31 u_1 u_5 u_4 u_2 u_3)) → (gl_and31 u_3 u_5 u_1 u_2 u_4))))

def gl_implication7140 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (gl_and30 u_1 u_2 u_3 u_4)) → ((¬ (gl_and31 u_3 u_5 u_1 u_2 u_4)) → ((¬ (gl_and31 u_1 u_5 u_4 u_2 u_3)) → (gl_and31 u_1 u_5 u_3 u_2 u_4))))

def gl_implication7141 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (gl_and30 u_1 u_2 u_3 u_4)) → ((¬ (gl_and31 u_3 u_5 u_1 u_2 u_4)) → ((¬ (gl_and31 u_1 u_5 u_3 u_2 u_4)) → (gl_and31 u_1 u_5 u_4 u_2 u_3))))

def gl_implication7248 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (gl_and31 u_1 u_2 u_3 u_4 u_5)) → (gl_and30 u_3 u_4 u_1 u_5))

def gl_implication7251 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (gl_and31 u_1 u_2 u_3 u_4 u_5)) → (gl_and31 u_3 u_2 u_1 u_4 u_5))

def gl_implication7252 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (gl_and30 u_1 u_2 u_3 u_4)) → (gl_and30 u_1 u_5 u_3 u_4))

def gl_implication7260 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (gl_and31 u_1 u_2 u_3 u_4 u_5)) → (gl_and30 u_1 u_4 u_5 u_3))

def gl_implication7261 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (gl_and30 u_1 u_2 u_3 u_4)) → (gl_and31 u_1 u_5 u_4 u_2 u_3))

def gl_implication74 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLSet α) (u_3 : GLTernaryRelation α) (u_4 : α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → (gl_preorder u_2 u_3 x_1 u_4)))

def gl_implication7689 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : GLSet α) (u_5 : α) (u_6 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → (∀ (x_3 : α), ((u_3 x_1 u_2 x_3) → ((gl_preorder u_4 u_3 x_3 u_5) → (u_6 x_3 x_2))))))

def gl_implication7836 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLTernaryRelation α) (u_8 : α) : Prop :=
  ((u_3 u_1 u_2) → ((u_3 u_4 u_5) → ((u_7 u_4 u_2 u_6) → ((u_7 u_1 u_5 u_6) → ((u_7 u_2 u_5 u_8) → (gl_dropFrame u_3 u_7 u_6 u_8 u_2 u_5 u_1 u_4))))))

def gl_implication79 {α : Type u} (u_1 : GLSet α) (u_2 : GLSet α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : GLSet α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → ((gl_preorder u_2 u_3 x_1 u_4) → (u_5 x_1))))

def gl_implication7942 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) : Prop :=
  ((¬ (gl_and23 u_1 u_2 u_3 u_4)) → (gl_and23 u_1 u_4 u_3 u_2))

def gl_implication7998 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) : Prop :=
  (∀ (x_1 : α), ((u_3 u_1 u_2 x_1) → (¬ (gl_mac u_4 u_3 u_5 u_6 u_7 x_1))))

def gl_implication9445 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((¬ (gl_and37 u_1 u_2 u_3 u_4 u_5)) → (gl_and39 u_3 u_6 u_4 u_5 u_1 u_2))

def gl_implication9472 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((¬ (gl_and37 u_1 u_2 u_3 u_4 u_5)) → (gl_and37 u_1 u_6 u_3 u_4 u_5))

def gl_incEq {α : Type u} (u_1 : GLTernaryRelation α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 u_3 u_4 x_1) → (¬ (gl_mac u_1 u_2 u_5 u_6 u_7 x_1)))))

def gl_lowerInClass {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 x_1 u_4 u_6) → (¬ (gl_preorder u_1 u_3 u_5 x_1)))))

def gl_muxGate {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((((((((gl_and37 u_3 u_1 u_4 u_5 u_6) ∨ (gl_and39 u_3 u_1 u_4 u_6 u_5 u_2)) ∨ (gl_and38 u_3 u_1 u_4 u_2 u_5 u_6)) ∨ (gl_and39 u_4 u_2 u_5 u_6 u_3 u_1)) ∨ (gl_and39 u_4 u_1 u_5 u_6 u_3 u_2)) ∨ (gl_and39 u_3 u_2 u_5 u_6 u_4 u_1)) ∨ (gl_and38 u_3 u_2 u_5 u_1 u_4 u_6)) ∨ (gl_and37 u_3 u_2 u_4 u_5 u_6))

def gl_notGate {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) : Prop :=
  ((gl_and23 u_3 u_1 u_4 u_2) ∨ (gl_and23 u_3 u_2 u_4 u_1))

def gl_or0 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : α) : Prop :=
  ((gl_inSequence u_1 u_2 u_3) ∨ (u_4 = u_2))

def gl_or10 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) : Prop :=
  ((u_1 = u_2) ∨ (gl_preorder u_3 u_4 u_5 u_6))

def gl_or106 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (((((gl_and37 u_1 u_2 u_3 u_4 u_5) ∨ (gl_and39 u_3 u_6 u_4 u_5 u_1 u_2)) ∨ (gl_and39 u_3 u_2 u_4 u_5 u_1 u_6)) ∨ (gl_and39 u_1 u_6 u_4 u_5 u_3 u_2)) ∨ (gl_and37 u_1 u_6 u_3 u_4 u_5))

def gl_or13 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : α) (u_5 : α) : Prop :=
  ((u_3 u_1 u_2) ∨ (gl_and23 u_1 u_4 u_2 u_5))

def gl_or138 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((((gl_and39 u_1 u_2 u_3 u_4 u_5 u_6) ∨ (gl_and39 u_5 u_6 u_3 u_4 u_1 u_2)) ∨ (gl_and38 u_5 u_6 u_3 u_2 u_1 u_4)) ∨ (gl_and37 u_5 u_6 u_1 u_3 u_4))

def gl_or17 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (gl_preorder u_1 u_5 u_6 u_7))

def gl_or18 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (gl_preorder u_1 u_2 u_4 u_3))

def gl_or180 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((((gl_and37 u_1 u_2 u_3 u_4 u_5) ∨ (gl_and39 u_3 u_6 u_4 u_5 u_1 u_2)) ∨ (gl_and39 u_3 u_2 u_4 u_5 u_1 u_6)) ∨ (gl_and37 u_1 u_6 u_3 u_4 u_5))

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

def gl_or244 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (((gl_and37 u_1 u_2 u_3 u_4 u_5) ∨ (gl_and39 u_3 u_2 u_4 u_5 u_1 u_6)) ∨ (gl_and37 u_1 u_6 u_3 u_4 u_5))

def gl_or25 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (¬ (u_5 = u_3)))

def gl_or258 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (((gl_and37 u_1 u_2 u_3 u_4 u_5) ∨ (gl_and39 u_1 u_2 u_3 u_5 u_4 u_6)) ∨ (gl_and39 u_3 u_6 u_4 u_5 u_1 u_2))

def gl_or263 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((gl_and39 u_1 u_2 u_3 u_4 u_5 u_6) ∨ (gl_and37 u_5 u_6 u_1 u_3 u_4))

def gl_or279 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((gl_and37 u_1 u_2 u_3 u_4 u_5) ∨ (gl_and37 u_1 u_6 u_3 u_4 u_5))

def gl_or28 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  (((gl_and30 u_1 u_2 u_3 u_4) ∨ (gl_and31 u_1 u_2 u_3 u_5 u_4)) ∨ (gl_and30 u_1 u_5 u_3 u_4))

def gl_or286 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((((gl_and37 u_1 u_2 u_3 u_4 u_5) ∨ (gl_and38 u_1 u_2 u_4 u_6 u_3 u_5)) ∨ (gl_and39 u_3 u_2 u_4 u_5 u_1 u_6)) ∨ (gl_and39 u_1 u_6 u_4 u_5 u_3 u_2))

def gl_or291 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : α) (u_10 : α) : Prop :=
  ((((((((gl_and57 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9) ∨ (gl_and61 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_10 u_8 u_9)) ∨ (gl_and60 u_3 u_10 u_1 u_2 u_4 u_5 u_6 u_7 u_8 u_9)) ∨ (gl_and60 u_1 u_2 u_3 u_10 u_6 u_7 u_4 u_8 u_9 u_5)) ∨ (gl_and60 u_1 u_10 u_3 u_2 u_4 u_5 u_6 u_7 u_8 u_9)) ∨ (gl_and60 u_3 u_2 u_1 u_10 u_6 u_7 u_4 u_8 u_9 u_5)) ∨ (gl_and58 u_1 u_10 u_3 u_4 u_6 u_2 u_7 u_8 u_9 u_5)) ∨ (gl_and60 u_6 u_2 u_1 u_10 u_3 u_4 u_8 u_5 u_7 u_9))

def gl_or292 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : α) (u_10 : α) : Prop :=
  ((((((((gl_and57 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9) ∨ (gl_and59 u_1 u_2 u_6 u_10 u_3 u_4 u_5 u_7 u_8 u_9)) ∨ (gl_and58 u_1 u_2 u_4 u_6 u_3 u_10 u_5 u_8 u_9 u_7)) ∨ (gl_and60 u_1 u_2 u_3 u_10 u_5 u_6 u_4 u_7 u_8 u_9)) ∨ (gl_and58 u_1 u_10 u_5 u_8 u_3 u_2 u_4 u_6 u_7 u_9)) ∨ (gl_and60 u_3 u_2 u_1 u_10 u_5 u_6 u_4 u_7 u_8 u_9)) ∨ (gl_and60 u_1 u_10 u_5 u_2 u_6 u_7 u_3 u_8 u_9 u_4)) ∨ (gl_and60 u_5 u_2 u_1 u_10 u_3 u_4 u_7 u_6 u_9 u_8))

def gl_or293 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) : Prop :=
  ((((((((gl_and48 u_1 u_2 u_3 u_4 u_5 u_6) ∨ (gl_and47 u_5 u_7 u_1 u_2 u_6 u_3 u_4)) ∨ (gl_and46 u_1 u_2 u_4 u_5 u_6 u_3 u_7)) ∨ (gl_and47 u_1 u_2 u_3 u_7 u_4 u_5 u_6)) ∨ (gl_and46 u_3 u_2 u_4 u_5 u_6 u_1 u_7)) ∨ (gl_and47 u_3 u_2 u_1 u_7 u_4 u_5 u_6)) ∨ (gl_and46 u_1 u_7 u_3 u_4 u_6 u_5 u_2)) ∨ (gl_and48 u_1 u_7 u_3 u_4 u_5 u_6))

def gl_or31 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  (((gl_and30 u_1 u_2 u_3 u_4) ∨ (gl_and31 u_1 u_5 u_3 u_2 u_4)) ∨ (gl_and31 u_1 u_5 u_4 u_2 u_3))

def gl_or33 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((gl_and31 u_1 u_2 u_3 u_4 u_5) ∨ (gl_and30 u_3 u_4 u_1 u_5))

def gl_or35 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((gl_and31 u_1 u_2 u_3 u_4 u_5) ∨ (gl_and31 u_3 u_2 u_1 u_4 u_5))

def gl_or36 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((gl_and30 u_1 u_2 u_3 u_4) ∨ (gl_and30 u_1 u_5 u_3 u_4))

def gl_or41 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((gl_and30 u_1 u_2 u_3 u_4) ∨ (gl_and31 u_1 u_5 u_4 u_2 u_3))

def gl_or42 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : α) : Prop :=
  ((((((((gl_and33 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8) ∨ (gl_and34 u_1 u_2 u_3 u_4 u_5 u_9 u_6 u_7 u_8)) ∨ (gl_and35 u_1 u_2 u_3 u_9 u_4 u_5 u_6 u_7 u_8)) ∨ (gl_and36 u_1 u_2 u_3 u_9 u_4 u_5 u_6 u_7 u_8)) ∨ (gl_and36 u_1 u_9 u_3 u_2 u_6 u_4 u_5 u_7 u_8)) ∨ (gl_and36 u_1 u_9 u_3 u_2 u_5 u_4 u_6 u_7 u_8)) ∨ (gl_and36 u_5 u_2 u_1 u_9 u_7 u_3 u_4 u_6 u_8)) ∨ (gl_and36 u_6 u_2 u_1 u_9 u_7 u_3 u_4 u_5 u_8))

def gl_or43 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((((gl_and37 u_1 u_2 u_3 u_4 u_5) ∨ (gl_and38 u_1 u_2 u_3 u_6 u_4 u_5)) ∨ (gl_and38 u_1 u_6 u_3 u_2 u_5 u_4)) ∨ (gl_and37 u_1 u_6 u_3 u_4 u_5))

def gl_or44 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((((gl_and37 u_1 u_2 u_3 u_4 u_5) ∨ (gl_and38 u_1 u_2 u_3 u_6 u_4 u_5)) ∨ (gl_and38 u_1 u_6 u_3 u_2 u_5 u_4)) ∨ (gl_and39 u_1 u_6 u_3 u_4 u_5 u_2))

def gl_or45 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  ((((((((gl_and40 u_1 u_2 u_3 u_4 u_5 u_6 u_7) ∨ (gl_and41 u_1 u_2 u_3 u_4 u_5 u_6 u_8 u_7)) ∨ (gl_and42 u_1 u_2 u_3 u_8 u_4 u_5 u_6 u_7)) ∨ (gl_and42 u_3 u_8 u_1 u_2 u_5 u_4 u_6 u_7)) ∨ (gl_and42 u_3 u_2 u_1 u_8 u_4 u_5 u_6 u_7)) ∨ (gl_and42 u_1 u_8 u_3 u_2 u_5 u_4 u_6 u_7)) ∨ (gl_and43 u_1 u_8 u_3 u_4 u_5 u_2 u_6 u_7)) ∨ (gl_and42 u_1 u_8 u_5 u_2 u_3 u_7 u_4 u_6))

def gl_or48 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (((((((gl_and37 u_1 u_2 u_3 u_4 u_5) ∨ (gl_and39 u_1 u_2 u_3 u_5 u_4 u_6)) ∨ (gl_and39 u_3 u_6 u_4 u_5 u_1 u_2)) ∨ (gl_and39 u_3 u_2 u_4 u_5 u_1 u_6)) ∨ (gl_and39 u_1 u_6 u_4 u_5 u_3 u_2)) ∨ (gl_and38 u_1 u_6 u_4 u_2 u_3 u_5)) ∨ (gl_and37 u_1 u_6 u_3 u_4 u_5))

def gl_or7 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) : Prop :=
  ((u_1 = u_2) ∨ (gl_preorder u_3 u_4 u_5 u_2))

def gl_or70 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((((((gl_and37 u_1 u_2 u_3 u_4 u_5) ∨ (gl_and39 u_1 u_2 u_3 u_5 u_4 u_6)) ∨ (gl_and39 u_3 u_6 u_4 u_5 u_1 u_2)) ∨ (gl_and39 u_3 u_2 u_4 u_5 u_1 u_6)) ∨ (gl_and39 u_1 u_6 u_4 u_5 u_3 u_2)) ∨ (gl_and37 u_1 u_6 u_3 u_4 u_5))

def gl_orGate {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((((gl_and30 u_3 u_1 u_4 u_5) ∨ (gl_and31 u_4 u_2 u_3 u_1 u_5)) ∨ (gl_and31 u_3 u_2 u_4 u_1 u_5)) ∨ (gl_and30 u_3 u_2 u_4 u_5))

def gl_ordered {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_3 x_1 x_2) → (∀ (x_3 : α) (x_4 : α), ((u_3 x_3 x_4) → ((gl_preorder u_1 u_2 x_1 x_3) → (gl_preorder u_1 u_2 x_4 x_2))))))

def gl_pairStep {α : Type u} (u_1 : GLTernaryRelation α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) (u_6 : α) (u_7 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1 u_3 u_4) → (∀ (x_2 : α), ((u_5 x_1 x_2) → (∀ (x_3 : α), ((u_5 u_4 x_3) → (gl_mac u_1 u_2 u_6 u_7 x_2 x_3)))))))

def gl_shlCell {α : Type u} (u_1 : GLTernaryRelation α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) : Prop :=
  ((gl_implication7995 u_2 u_6 u_3 u_7) ∧ (gl_implication7996 u_2 u_5 u_3 u_4 u_1))

def gl_shlSplitEq {α : Type u} (u_1 : GLTernaryRelation α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_6 u_7 x_1) → (¬ (gl_mac u_1 u_2 u_3 u_4 u_5 x_1)))))

def gl_strictOrder {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∧ (¬ (u_3 = u_4)))

def gl_termAt {α : Type u} (u_1 : GLTernaryRelation α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLBinaryRelation α) (u_5 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_4 u_2 x_1) → (¬ (gl_existence30 u_2 u_3 x_1 u_5 u_1)))))

def gl_xnorGate {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((((gl_and31 u_3 u_1 u_5 u_2 u_4) ∨ (gl_and31 u_3 u_1 u_4 u_2 u_5)) ∨ (gl_and31 u_4 u_1 u_3 u_2 u_5)) ∨ (gl_and30 u_3 u_2 u_4 u_5))

def gl_xorGate {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((((gl_and30 u_3 u_1 u_4 u_5) ∨ (gl_and31 u_4 u_2 u_3 u_1 u_5)) ∨ (gl_and31 u_3 u_2 u_4 u_1 u_5)) ∨ (gl_and31 u_3 u_2 u_5 u_1 u_4))

def gl_addToSet {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLSet α) : Prop :=
  ((gl_implication6540 u_3 u_1 u_2) ∧ (gl_implication6541 u_1 u_2 u_3))

def gl_adderEq {α : Type u} (u_1 : GLTernaryRelation α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 u_3 u_4 x_1) → (¬ (gl_incEq u_1 u_2 x_1 u_5 u_6 u_7 u_8)))))

def gl_agreeBelow {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : GLBinaryRelation α) (u_5 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_4 x_1 x_2) → ((gl_strictOrder u_1 u_2 x_1 u_3) → (u_5 x_1 x_2))))

def gl_agreeBetween {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) (u_6 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_5 x_1 x_2) → ((u_1 x_1) → ((gl_preorder u_1 u_2 u_3 x_1) → ((gl_strictOrder u_1 u_2 x_1 u_4) → (u_6 x_1 x_2))))))

def gl_and26 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLTernaryRelation α) (u_8 : GLSet α) : Prop :=
  (((u_4 u_1 u_2 u_3) ∧ (u_7 u_3 u_5 u_6)) ∧ (gl_strictOrder u_8 u_7 u_5 u_2))

def gl_and32 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  ((gl_xorGate u_1 u_2 u_3 u_4 u_5) ∧ (gl_orGate u_1 u_2 u_6 u_7 u_8))

def gl_andOut {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_andGate u_2 u_3 u_4 u_5 x_1)))))

def gl_bezEq {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_existence13 u_1 u_5 u_6 x_1 u_3 u_7 u_8 u_4 u_2)))))

def gl_bitSeq {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_4 x_1 x_2) → (gl_strictOrder u_1 u_2 x_2 u_3)))

def gl_carryCell {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_andGate u_1 u_2 u_4 u_5 x_1) → (¬ (gl_orGate u_1 u_2 u_3 x_1 u_6)))))

def gl_classCarryLow {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_6 x_1 x_2) → ((u_1 x_1) → ((gl_preorder u_1 u_3 u_4 x_1) → ((gl_lowerInClass u_1 u_2 u_3 u_4 u_5 x_1) → (u_7 x_1 x_2))))))

def gl_divisorSet {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : GLSet α) : Prop :=
  ((((gl_implication41 u_6 u_1 u_2 u_4) ∧ (gl_implication42 u_6 u_1 u_2 u_5)) ∧ (gl_implication42 u_6 u_1 u_3 u_5)) ∧ (gl_implication6569 u_1 u_2 u_4 u_5 u_3 u_6))

def gl_exclBelow {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_6 x_1 x_2) → (∀ (x_3 : α), ((u_7 x_1 x_3) → ((gl_strictOrder u_1 u_2 x_1 u_5) → (u_3 x_2 x_3 u_4))))))

def gl_exclClassBelow {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_7 x_1 x_2) → (∀ (x_3 : α), ((u_8 x_1 x_3) → ((gl_preorder u_1 u_3 u_5 x_1) → ((gl_strictOrder u_1 u_2 x_1 u_6) → (u_3 x_2 x_3 u_4)))))))

def gl_existence27 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_EnumerationRelationSet1 u_1 u_2 x_1) → (¬ (x_1 = u_3)))))

def gl_existence28 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_EnumerationRelationSet1 u_1 u_2 x_1) → (¬ (u_3 = x_1)))))

def gl_existence44 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_incEq u_3 u_4 u_5 u_6 u_7 x_1 u_8)))))

def gl_existence50 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_existence49 x_1 u_3 u_2 u_4 u_5 u_6)))))

def gl_existence55 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_muxGate u_3 u_4 u_5 u_6 x_1 u_7)))))

def gl_existence56 {α : Type u} (u_1 : GLTernaryRelation α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : GLSet α) (u_7 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_mac u_1 u_2 u_3 u_4 u_5 x_1) → (¬ (gl_strictOrder u_6 u_1 u_7 x_1)))))

def gl_existence67 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_strictOrder u_3 u_4 u_5 x_1)))))

def gl_existence72 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_existence71 u_3 u_4 u_5 u_6 x_1 u_7)))))

def gl_existence77 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_existence76 x_1 u_3 u_4 u_5 u_6 u_7)))))

def gl_fXY {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLSet α) (u_3 : GLSet α) : Prop :=
  ((((gl_implication0 u_1 u_2) ∧ (gl_implication1 u_1 u_3)) ∧ (gl_implication6 u_2 u_3 u_1)) ∧ (gl_implication7 u_2 u_1))

def gl_fXYZ {α : Type u} (u_1 : GLTernaryRelation α) (u_2 : GLSet α) (u_3 : GLSet α) (u_4 : GLSet α) : Prop :=
  (((((gl_implication11 u_1 u_2) ∧ (gl_implication12 u_1 u_3)) ∧ (gl_implication13 u_1 u_4)) ∧ (gl_implication18 u_2 u_3 u_4 u_1)) ∧ (gl_implication19 u_2 u_3 u_1))

def gl_halfAdder {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((gl_xorGate u_1 u_2 u_3 u_4 u_5) ∧ (gl_andGate u_1 u_2 u_3 u_4 u_6))

def gl_implication11094 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((¬ (gl_and39 u_1 u_2 u_3 u_4 u_5 u_6)) → (gl_or244 u_5 u_6 u_1 u_3 u_4 u_2))

def gl_implication11478 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((¬ (gl_and39 u_1 u_2 u_3 u_4 u_5 u_6)) → (gl_or279 u_5 u_2 u_1 u_3 u_4 u_6))

def gl_implication11520 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((¬ (gl_and39 u_1 u_2 u_3 u_4 u_5 u_6)) → (gl_or263 u_3 u_6 u_5 u_4 u_1 u_2))

def gl_implication11768 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((¬ (gl_and38 u_1 u_2 u_3 u_4 u_5 u_6)) → (gl_or70 u_1 u_4 u_5 u_3 u_6 u_2))

def gl_implication11860 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((¬ (gl_and39 u_1 u_2 u_3 u_4 u_5 u_6)) → ((¬ (gl_and39 u_5 u_6 u_3 u_4 u_1 u_2)) → ((¬ (gl_and38 u_5 u_6 u_3 u_2 u_1 u_4)) → ((¬ (gl_and37 u_5 u_6 u_1 u_3 u_4)) → (gl_or258 u_5 u_2 u_1 u_3 u_4 u_6)))))

def gl_implication13374 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((¬ (gl_and39 u_1 u_2 u_3 u_4 u_5 u_6)) → (gl_or106 u_1 u_2 u_3 u_5 u_4 u_6))

def gl_implication14495 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (gl_and31 u_1 u_2 u_3 u_4 u_5)) → ((¬ (gl_and30 u_1 u_4 u_5 u_3)) → (gl_or35 u_1 u_2 u_5 u_4 u_3)))

def gl_implication19786 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : GLBinaryRelation α) (u_5 : α) (u_6 : α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → (∀ (x_3 : α), ((u_2 x_1 x_3) → (∀ (x_4 : α), ((u_3 x_1 x_4) → (∀ (x_5 : α), ((u_4 x_4 x_5) → (gl_andGate u_5 u_6 x_2 x_3 x_5)))))))))

def gl_implication19796 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : GLBinaryRelation α) (u_5 : α) (u_6 : α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → (∀ (x_3 : α), ((u_2 x_1 x_3) → (∀ (x_4 : α), ((u_3 x_1 x_4) → (∀ (x_5 : α), ((u_4 x_4 x_5) → (gl_xorGate u_5 u_6 x_2 x_3 x_5)))))))))

def gl_implication198 {α : Type u} (u_1 : GLSet α) (u_2 : GLSet α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (gl_and22 x_1 u_2 u_3 u_4 u_5)))

def gl_implication20140 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) : Prop :=
  ((u_1 = u_2) → ((u_3 = u_2) → (∀ (x_1 : α), ((x_1 = u_2) → (gl_orGate u_2 u_4 u_1 u_3 x_1)))))

def gl_implication20141 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) : Prop :=
  ((u_1 = u_2) → ((u_3 = u_4) → (∀ (x_1 : α), ((x_1 = u_2) → (gl_orGate u_4 u_2 u_3 u_1 x_1)))))

def gl_implication20142 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) : Prop :=
  ((u_1 = u_2) → ((u_3 = u_4) → (∀ (x_1 : α), ((x_1 = u_2) → (gl_orGate u_4 u_2 u_1 u_3 x_1)))))

def gl_implication20143 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) : Prop :=
  ((u_1 = u_2) → ((u_3 = u_2) → (∀ (x_1 : α), ((x_1 = u_2) → (gl_orGate u_4 u_2 u_1 u_3 x_1)))))

def gl_implication20548 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) : Prop :=
  ((¬ (gl_strictOrder u_1 u_2 u_3 u_4)) → (gl_preorder u_1 u_2 u_4 u_3))

def gl_implication20559 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((¬ (gl_lowerInClass u_1 u_2 u_3 u_4 u_5 u_6)) → (gl_preorder u_1 u_3 u_5 u_6))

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

def gl_implication7080 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : α) (u_5 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_2 u_1 x_1) → (∀ (x_2 : α), ((u_3 u_1 x_2) → ((u_5 x_1 x_2 u_4) → (gl_termAt u_5 u_1 u_3 u_2 u_4))))))

def gl_implication7081 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLTernaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → (gl_termAt u_2 x_1 u_3 u_4 x_2)))

def gl_implication7153 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) : Prop :=
  ((u_1 = u_2) → ((u_3 = u_2) → (∀ (x_1 : α), ((x_1 = u_2) → (gl_andGate u_2 u_4 u_1 u_3 x_1)))))

def gl_implication7154 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) : Prop :=
  ((u_1 = u_2) → ((u_3 = u_4) → (∀ (x_1 : α), ((x_1 = u_2) → (gl_andGate u_2 u_4 u_1 u_3 x_1)))))

def gl_implication7155 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) : Prop :=
  ((u_1 = u_2) → ((u_3 = u_4) → (∀ (x_1 : α), ((x_1 = u_2) → (gl_andGate u_2 u_4 u_3 u_1 x_1)))))

def gl_implication7156 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) : Prop :=
  ((u_1 = u_2) → ((u_3 = u_2) → (∀ (x_1 : α), ((x_1 = u_2) → (gl_andGate u_4 u_2 u_1 u_3 x_1)))))

def gl_implication7171 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) : Prop :=
  ((u_1 = u_2) → ((u_3 = u_2) → (∀ (x_1 : α), ((x_1 = u_2) → (gl_xorGate u_2 u_4 u_1 u_3 x_1)))))

def gl_implication7172 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) : Prop :=
  ((u_1 = u_2) → ((u_3 = u_4) → (∀ (x_1 : α), ((x_1 = u_2) → (gl_xorGate u_4 u_2 u_3 u_1 x_1)))))

def gl_implication7173 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) : Prop :=
  ((u_1 = u_2) → ((u_3 = u_4) → (∀ (x_1 : α), ((x_1 = u_2) → (gl_xorGate u_4 u_2 u_1 u_3 x_1)))))

def gl_implication7174 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) : Prop :=
  ((u_1 = u_2) → (∀ (x_1 : α), ((x_1 = u_3) → ((u_4 = u_2) → (gl_xorGate u_3 u_2 u_1 u_4 x_1)))))

def gl_implication7264 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (gl_and31 u_1 u_2 u_3 u_4 u_5)) → (gl_or28 u_3 u_2 u_1 u_5 u_4))

def gl_implication7266 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (gl_and30 u_1 u_2 u_3 u_4)) → ((¬ (gl_and31 u_1 u_2 u_3 u_5 u_4)) → (gl_or33 u_3 u_2 u_1 u_5 u_4)))

def gl_implication7279 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (gl_and31 u_1 u_2 u_3 u_4 u_5)) → (gl_or36 u_1 u_2 u_3 u_5 u_4))

def gl_implication7288 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (gl_and31 u_1 u_2 u_3 u_4 u_5)) → (gl_or41 u_1 u_4 u_3 u_5 u_2))

def gl_implication7296 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (gl_and31 u_1 u_2 u_3 u_4 u_5)) → (gl_or31 u_3 u_4 u_1 u_5 u_2))

def gl_implication7301 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (gl_and30 u_1 u_2 u_3 u_4)) → ((¬ (gl_and31 u_1 u_5 u_4 u_2 u_3)) → (gl_or35 u_3 u_5 u_1 u_2 u_4)))

def gl_implication7302 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  ((¬ (gl_and31 u_1 u_2 u_3 u_4 u_5)) → ((¬ (gl_and31 u_3 u_2 u_1 u_4 u_5)) → (gl_or41 u_3 u_4 u_1 u_5 u_2)))

def gl_implication7676 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : α) (u_5 : α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → (∀ (x_3 : α), ((u_2 x_1 x_3) → (∀ (x_4 : α), ((u_3 x_1 x_4) → (∀ (x_5 : α), ((u_2 x_4 x_5) → (gl_andGate u_4 u_5 x_3 x_2 x_5)))))))))

def gl_implication7688 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((gl_strictOrder u_1 u_2 x_1 u_3) → ((gl_preorder u_1 u_2 x_1 u_4) → (u_6 x_1 u_5))))

def gl_implication7704 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → (∀ (x_3 : α), ((u_2 x_1 x_3) → (∀ (x_4 : α), ((u_3 x_1 x_4) → (gl_muxGate u_4 u_5 u_6 x_2 x_3 x_4)))))))

def gl_implication7757 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) : Prop :=
  (∀ (x_1 : α), ((u_3 u_1 u_2 x_1) → ((gl_mac u_3 u_4 u_5 u_6 u_7 x_1) → (gl_incEq u_3 u_4 u_1 u_2 u_5 u_6 u_7))))

def gl_implication7837 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : α) (u_5 : α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → (∀ (x_3 : α), ((u_2 x_1 x_3) → (∀ (x_4 : α), ((u_3 x_1 x_4) → (gl_xnorGate u_4 u_5 x_2 x_3 x_4)))))))

def gl_implication7943 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLBinaryRelation α) (u_3 : α) (u_4 : α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → (∀ (x_3 : α), ((u_2 x_1 x_3) → (gl_notGate u_3 u_4 x_2 x_3)))))

def gl_implication7954 {α : Type u} (u_1 : α) (u_2 : GLTernaryRelation α) (u_3 : GLSet α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_2 x_1 u_1 x_2) → ((gl_strictOrder u_3 u_2 u_4 x_2) → ((gl_preorder u_3 u_2 x_1 u_4) → (u_6 x_1 u_5)))))

def gl_implication7997 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : α) (u_4 : GLBinaryRelation α) (u_5 : GLBinaryRelation α) (u_6 : α) (u_7 : GLTernaryRelation α) : Prop :=
  ((gl_implication7995 u_1 u_2 u_3 u_4) → ((gl_implication7996 u_1 u_5 u_3 u_6 u_7) → (gl_shlCell u_7 u_1 u_3 u_6 u_5 u_2 u_4)))

def gl_implication9483 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((¬ (gl_and38 u_1 u_2 u_3 u_4 u_5 u_6)) → (gl_or48 u_1 u_2 u_3 u_5 u_6 u_4))

def gl_implication9573 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((¬ (gl_and37 u_1 u_2 u_3 u_4 u_5)) → ((¬ (gl_and39 u_1 u_2 u_3 u_5 u_4 u_6)) → ((¬ (gl_and38 u_1 u_2 u_3 u_6 u_4 u_5)) → ((¬ (gl_and39 u_3 u_6 u_4 u_5 u_1 u_2)) → (gl_or138 u_3 u_2 u_4 u_5 u_1 u_6)))))

def gl_implication9880 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((¬ (gl_and39 u_1 u_2 u_3 u_4 u_5 u_6)) → (gl_or180 u_1 u_6 u_5 u_3 u_4 u_2))

def gl_interval {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLSet α) : Prop :=
  (((((gl_implication41 u_5 u_1 u_2 u_3) ∧ (gl_implication42 u_5 u_1 u_2 u_4)) ∧ (gl_implication43 u_1 u_2 u_3 u_4 u_5)) ∧ (u_1 u_3)) ∧ (u_1 u_4))

def gl_limitSequence {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : GLBinaryRelation α) (u_5 : GLBinaryRelation α) : Prop :=
  (((gl_implication74 u_5 u_1 u_2 u_3) ∧ (gl_implication75 u_5 u_4)) ∧ (gl_agree u_1 u_2 u_3 u_4 u_5))

def gl_limitSet {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLSet α) (u_4 : α) (u_5 : GLSet α) : Prop :=
  (((gl_subset u_5 u_3) ∧ (gl_implication42 u_5 u_1 u_2 u_4)) ∧ (gl_implication79 u_3 u_1 u_2 u_4 u_5))

def gl_loAndCell {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : GLBinaryRelation α) (u_5 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_4 u_3 x_1) → (¬ (gl_andGate u_1 u_2 x_1 u_1 u_5)))))

def gl_minimum {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLSet α) (u_4 : α) : Prop :=
  ((u_3 u_4) ∧ (gl_implication41 u_3 u_1 u_2 u_4))

def gl_or15 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) : Prop :=
  ((u_1 = u_2) ∨ (gl_strictOrder u_3 u_4 u_1 u_2))

def gl_or16 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (gl_strictOrder u_1 u_5 u_4 u_3))

def gl_or19 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (gl_strictOrder u_1 u_2 u_5 u_6))

def gl_or294 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (gl_strictOrder u_1 u_2 u_4 u_3))

def gl_or295 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) (u_6 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∨ (gl_lowerInClass u_1 u_5 u_2 u_6 u_3 u_4))

def gl_orOut {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_orGate u_2 u_3 u_4 u_5 x_1)))))

def gl_prime {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_5 u_6) ∧ (gl_implication6617 u_1 u_3 u_6 u_4))

def gl_sumBit {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_xorGate u_1 u_2 u_3 u_4 x_1) → (¬ (gl_xorGate u_1 u_2 x_1 u_5 u_6)))))

def gl_xorOut {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_xorGate u_2 u_3 u_4 u_5 x_1)))))

def gl_zeroAbove {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((gl_strictOrder u_1 u_2 u_4 x_1) → ((gl_preorder u_1 u_2 x_1 u_5) → (u_6 x_1 u_3))))

def gl_zeroBetween {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((gl_preorder u_1 u_2 u_5 x_1) → ((gl_strictOrder u_1 u_2 x_1 u_6) → ((gl_preorder u_1 u_2 x_1 u_4) → (u_7 x_1 u_3)))))

def gl_NaturalNumbers {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : GLTernaryRelation α) : Prop :=
  ((((((((((((((u_1 u_2) ∧ (gl_fXY u_3 u_1 u_1)) ∧ (gl_implication9 u_1 u_2 u_3)) ∧ (gl_implication10 u_1 u_3)) ∧ (gl_fXYZ u_4 u_1 u_1 u_1)) ∧ (gl_implication21 u_1 u_2 u_4)) ∧ (gl_implication22 u_1 u_2 u_4)) ∧ (gl_implication23 u_1 u_3 u_4)) ∧ (gl_implication24 u_1 u_3 u_4)) ∧ (gl_fXYZ u_5 u_1 u_1 u_1)) ∧ (gl_implication25 u_1 u_2 u_5)) ∧ (gl_implication26 u_2 u_1 u_5)) ∧ (gl_implication27 u_1 u_3 u_5 u_4)) ∧ (gl_implication28 u_1 u_3 u_5 u_4))

def gl_and49 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : α) (u_10 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) ∧ (gl_carryCell u_5 u_6 u_7 u_8 u_9 u_10))

def gl_and50 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  ((gl_carryCell u_1 u_2 u_3 u_4 u_5 u_6) ∧ (gl_andGate u_1 u_2 u_4 u_7 u_8))

def gl_appendToSequence {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLBinaryRelation α) : Prop :=
  ((gl_implication6546 u_4 u_3 u_1 u_2) ∧ (gl_implication6547 u_3 u_1 u_2 u_4))

def gl_existence10 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLSet α) (u_4 : α) (u_5 : α) : Prop :=
  (¬ (∀ (x_1 : GLSet α), ((gl_limitSet u_1 u_2 u_3 u_4 x_1) → (¬ (¬ (gl_interval u_1 u_2 u_4 u_5 x_1))))))

def gl_existence136 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_halfAdder u_3 u_4 u_5 x_1 u_6 u_7)))))

def gl_existence138 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_sumBit u_3 u_4 u_5 u_6 x_1 u_7)))))

def gl_existence15 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLTernaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_and26 u_2 u_3 x_1 u_4 u_5 u_6 u_7 u_1)))))

def gl_existence19 {α : Type u} (u_1 : α) (u_2 : GLSet α) (u_3 : GLTernaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLSet α), ((gl_EnumerationSet1 u_1 x_1) → (¬ (gl_interval u_2 u_3 u_1 u_1 x_1)))))

def gl_existence2 {α : Type u} (u_1 : GLSet α) (u_2 : GLSet α) (u_3 : α) (u_4 : GLBinaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLTernaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_fXY x_1 u_1 u_2) → (¬ (gl_and0 u_3 u_4 x_1 u_5 u_6 u_1 u_7 u_8)))))

def gl_existence21 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) : Prop :=
  (¬ (∀ (x_1 : GLSet α), ((gl_addToSet u_1 u_2 x_1) → (¬ (gl_interval u_3 u_4 u_5 u_2 x_1)))))

def gl_existence31 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_adderEq u_3 u_4 u_5 u_6 u_7 u_8 x_1 u_9)))))

def gl_existence37 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_andGate u_1 u_2 u_3 u_4 x_1) → (¬ (gl_and32 u_1 u_2 u_3 u_4 u_5 u_6 x_1 u_7)))))

def gl_existence45 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : α) (u_4 : GLTernaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_existence44 u_3 u_2 u_4 u_5 u_6 x_1 u_7 u_8)))))

def gl_existence52 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_existence44 u_1 u_3 u_4 u_5 u_6 u_7 u_8 x_1)))))

def gl_existence57 {α : Type u} (u_1 : GLTernaryRelation α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : GLSet α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_mac u_1 u_2 u_3 u_4 u_5 x_1) → (¬ (gl_existence56 u_1 u_2 u_6 u_7 u_5 u_8 x_1)))))

def gl_existence68 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : GLSet α) (u_5 : GLTernaryRelation α) (u_6 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_existence67 x_1 u_3 u_4 u_5 u_6)))))

def gl_existence7 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLSet α) (u_4 : α) (u_5 : α) : Prop :=
  (¬ (∀ (x_1 : GLSet α), ((gl_limitSet u_1 u_2 u_3 u_4 x_1) → (¬ (gl_interval u_1 u_2 u_5 u_4 x_1)))))

def gl_existence73 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_existence72 u_1 u_3 u_4 u_5 u_6 x_1 u_7)))))

def gl_existence8 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLSet α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (¬ (∀ (x_1 : GLSet α), ((gl_limitSet u_1 u_2 u_3 u_4 x_1) → (¬ (¬ (gl_interval u_1 u_2 u_5 u_6 x_1))))))

def gl_existence84 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_carryCell u_3 u_4 u_5 x_1 u_3 u_6)))))

def gl_existence9 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLSet α) (u_4 : α) (u_5 : α) : Prop :=
  (¬ (∀ (x_1 : GLSet α), ((gl_limitSet u_1 u_2 u_3 u_4 x_1) → (¬ (¬ (gl_interval u_1 u_2 u_5 u_4 x_1))))))

def gl_hasMinimum {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLSet α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_minimum u_1 u_2 u_3 x_1)))))

def gl_implication19484 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → ((gl_andGate u_2 u_3 u_4 u_5 x_1) → (gl_andOut u_1 u_2 u_3 u_4 u_5))))

def gl_implication19568 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLSet α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → ((gl_preorder u_2 u_3 u_4 x_1) → ((gl_strictOrder u_2 u_5 x_1 u_6) → (gl_loAndCell u_7 u_8 x_1 u_9 x_2)))))

def gl_implication19808 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (∀ (x_1 : α), ((gl_xorGate u_1 u_2 u_3 u_4 x_1) → ((gl_xorGate u_1 u_2 x_1 u_5 u_6) → (gl_sumBit u_1 u_2 u_3 u_4 u_5 u_6))))

def gl_implication19810 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : GLBinaryRelation α) (u_5 : α) (u_6 : α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → (∀ (x_3 : α), ((u_2 x_1 x_3) → (∀ (x_4 : α), ((u_3 x_1 x_4) → (∀ (x_5 : α), ((u_4 x_1 x_5) → (gl_sumBit u_5 u_6 x_2 x_3 x_4 x_5)))))))))

def gl_implication19967 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLSet α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → ((gl_strictOrder u_2 u_3 x_1 u_4) → (gl_loAndCell u_5 u_6 x_1 u_7 x_2))))

def gl_implication20138 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → ((gl_orGate u_2 u_3 u_4 u_5 x_1) → (gl_orOut u_1 u_2 u_3 u_4 u_5))))

def gl_implication20228 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → ((gl_xorGate u_2 u_3 u_4 u_5 x_1) → (gl_xorOut u_1 u_2 u_3 u_4 u_5))))

def gl_implication44 {α : Type u} (u_1 : GLSet α) (u_2 : GLSet α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) : Prop :=
  ((gl_implication41 u_1 u_2 u_3 u_4) → ((gl_implication42 u_1 u_2 u_3 u_5) → ((gl_implication43 u_2 u_3 u_4 u_5 u_1) → ((u_2 u_4) → ((u_2 u_5) → (gl_interval u_2 u_3 u_4 u_5 u_1))))))

def gl_implication6568 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((u_1 x_2) → (∀ (x_3 : α), ((u_3 u_2 x_3 x_1) → (∀ (x_4 : α), ((u_3 u_4 x_4 x_2) → ((u_6 x_2 u_5 x_1) → (gl_bezEq u_1 u_6 u_3 u_5 u_2 x_3 u_4 x_4))))))))))

def gl_implication6572 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLSet α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_minimum u_1 u_2 u_3 x_1))))

def gl_implication6618 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) (u_6 : α) : Prop :=
  ((gl_preorder u_1 u_2 u_3 u_4) → ((gl_implication6617 u_1 u_5 u_4 u_6) → (gl_prime u_1 u_2 u_5 u_6 u_3 u_4)))

def gl_implication7072 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  (∀ (x_1 : α), ((u_3 u_1 u_2 x_1) → (∀ (x_2 : α), ((u_3 x_1 u_4 x_2) → ((gl_mac u_3 u_5 u_6 u_7 u_8 x_2) → (gl_adderEq u_3 u_5 u_1 u_2 u_4 u_6 u_7 u_8))))))

def gl_implication7073 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLTernaryRelation α) (u_8 : α) : Prop :=
  (∀ (x_1 : α), ((u_3 u_1 u_2 x_1) → (∀ (x_2 : α), ((u_3 x_1 u_4 x_2) → (∀ (x_3 : α), ((u_7 u_5 u_6 x_3) → ((u_3 u_8 x_3 x_2) → (gl_adderEq u_3 u_7 u_1 u_2 u_4 u_8 u_5 u_6))))))))

def gl_implication7874 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : GLBinaryRelation α) (u_5 : α) (u_6 : α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → (∀ (x_3 : α), ((u_2 x_1 x_3) → (∀ (x_4 : α), ((u_3 x_1 x_4) → (∀ (x_5 : α), ((u_4 x_1 x_5) → (∀ (x_6 : α), ((u_2 x_5 x_6) → (gl_halfAdder u_5 u_6 x_2 x_3 x_4 x_6)))))))))))

def gl_implication8 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLSet α) (u_3 : GLSet α) : Prop :=
  ((gl_implication0 u_1 u_2) → ((gl_implication1 u_1 u_3) → ((gl_implication6 u_2 u_3 u_1) → ((gl_implication7 u_2 u_1) → (gl_fXY u_1 u_2 u_3)))))

def gl_muxCell {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) (u_6 : GLBinaryRelation α) (u_7 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_5 u_3 x_1) → (¬ (gl_existence55 u_3 u_6 u_1 u_2 u_4 x_1 u_7)))))

def gl_or14 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  ((gl_bezEq u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8) ∨ (gl_bezEq u_1 u_2 u_3 u_4 u_7 u_8 u_5 u_6))

def gl_primeseq {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_6 x_1 x_2) → (gl_prime u_1 u_2 u_3 u_4 u_5 x_2)))

def gl_sequence {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLSet α), ((gl_interval u_1 u_2 u_3 u_4 x_1) → (¬ (gl_fXY u_5 x_1 u_1)))))

def gl_sumBitOut {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_sumBit u_2 u_3 u_4 u_5 u_6 x_1)))))

def gl_AnchorFTA {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : GLBinaryRelation α) : Prop :=
  ((((gl_NaturalNumbers u_1 u_2 u_3 u_4 u_5) ∧ (u_3 u_2 u_6)) ∧ (u_3 u_6 u_7)) ∧ (gl_identity u_1 u_8))

def gl_AnchorGauss {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : GLBinaryRelation α) : Prop :=
  ((((gl_NaturalNumbers u_1 u_2 u_3 u_4 u_5) ∧ (u_3 u_2 u_6)) ∧ (u_3 u_6 u_7)) ∧ (gl_identity u_1 u_8))

def gl_AnchorPeano {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : α) : Prop :=
  ((gl_NaturalNumbers u_1 u_2 u_3 u_4 u_5) ∧ (u_3 u_2 u_6))

def gl_bitWord {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) : Prop :=
  ((gl_sequence u_1 u_2 u_3 u_5 u_6) ∧ (gl_bitSeq u_1 u_2 u_4 u_6))

def gl_carrySpan {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) : Prop :=
  (((((gl_sequence u_1 u_2 u_4 u_5 u_7) ∧ (gl_sequence u_1 u_2 u_4 u_5 u_8)) ∧ (gl_sequence u_1 u_2 u_4 u_5 u_9)) ∧ (gl_agreeBelow u_1 u_2 u_6 u_7 u_9)) ∧ (gl_carryStep u_2 u_3 u_6 u_7 u_8 u_9))

def gl_classSpan {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) : Prop :=
  ((((gl_sequence u_1 u_2 u_4 u_5 u_7) ∧ (gl_sequence u_1 u_2 u_4 u_5 u_8)) ∧ (gl_sequence u_1 u_2 u_4 u_5 u_9)) ∧ (gl_implication19937 u_7 u_8 u_1 u_3 u_6 u_2 u_9))

def gl_existence11 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : GLBinaryRelation α) (u_5 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_limitSequence u_1 u_2 u_3 u_4 x_1) → (¬ (gl_sequence u_1 u_2 u_5 u_3 x_1)))))

def gl_existence12 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : GLBinaryRelation α) (u_5 : α) (u_6 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_limitSequence u_1 u_2 u_3 u_4 x_1) → (¬ (¬ (gl_sequence u_1 u_2 u_5 u_6 x_1))))))

def gl_existence139 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_existence138 u_1 u_3 u_4 u_5 u_6 x_1 u_7)))))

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

def gl_existence32 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : α) (u_4 : GLTernaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_existence31 u_3 u_2 u_4 u_5 u_6 u_7 x_1 u_8 u_9)))))

def gl_existence38 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_andGate u_1 u_2 u_3 u_4 x_1) → (¬ (gl_existence37 u_1 u_2 u_5 u_6 u_7 x_1 u_8)))))

def gl_existence43 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_sequence u_3 u_4 u_5 x_1 u_6)))))

def gl_existence46 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : α) (u_4 : GLBinaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : GLTernaryRelation α) (u_7 : α) (u_8 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_existence45 u_3 u_4 u_1 u_5 u_6 u_7 u_8 x_1)))))

def gl_existence53 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : GLBinaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : GLTernaryRelation α) (u_7 : α) (u_8 : α) (u_9 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_existence52 x_1 u_3 u_4 u_5 u_6 u_7 u_8 u_9)))))

def gl_existence58 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLSet α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_existence57 u_3 u_4 u_5 u_6 x_1 u_7 u_8 u_9)))))

def gl_existence81 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : α) (u_10 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_and49 u_3 u_4 u_5 u_1 u_6 u_7 u_8 u_9 x_1 u_10)))))

def gl_existence85 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_and50 u_3 u_4 u_5 u_6 u_7 u_8 x_1 u_9)))))

def gl_fold {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : GLBinaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  (¬ (∀ (x_1 : GLSet α), ((gl_interval u_1 u_3 u_6 u_7 x_1) → (¬ (gl_existence2 x_1 u_1 u_6 u_5 u_7 u_8 u_2 u_4)))))

def gl_implication20204 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((gl_xorGate u_2 u_3 u_4 u_5 x_2) → ((gl_xorGate u_2 u_3 x_2 u_6 x_1) → (gl_sumBitOut u_1 u_2 u_3 u_4 u_5 u_6))))))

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

def gl_implication7189 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_2 u_1 x_1) → (gl_sequence u_3 u_4 u_5 x_1 u_6)))

def gl_implication7933 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) : Prop :=
  (∀ (x_1 : α), ((u_2 u_1 x_1) → (∀ (x_2 : α), ((u_3 u_1 x_2) → ((gl_muxGate u_4 u_5 u_6 x_1 x_2 u_7) → (gl_muxCell u_4 u_5 u_1 u_6 u_2 u_3 u_7))))))

def gl_loCell {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : GLBinaryRelation α) (u_5 : GLBinaryRelation α) (u_6 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_4 u_3 x_1) → (¬ (gl_existence84 u_3 u_5 u_1 u_2 x_1 u_6)))))

def gl_muxWord {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) : Prop :=
  ((((gl_sequence u_1 u_2 u_3 u_5 u_7) ∧ (gl_sequence u_1 u_2 u_3 u_5 u_8)) ∧ (gl_sequence u_1 u_2 u_3 u_5 u_9)) ∧ (gl_implication7704 u_7 u_8 u_9 u_3 u_4 u_6))

def gl_notWord {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) : Prop :=
  (((gl_sequence u_1 u_2 u_3 u_5 u_6) ∧ (gl_sequence u_1 u_2 u_3 u_5 u_7)) ∧ (gl_implication7943 u_6 u_7 u_3 u_4))

def gl_pairAt {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : GLBinaryRelation α) (u_5 : GLBinaryRelation α) (u_6 : α) (u_7 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_4 u_3 x_1) → (¬ (gl_existence136 u_3 u_5 u_1 u_2 x_1 u_7 u_6)))))

def gl_pow2Seq {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLBinaryRelation α) : Prop :=
  (((gl_sequence u_1 u_3 u_5 u_8 u_9) ∧ (u_9 u_5 u_6)) ∧ (gl_implication7184 u_2 u_9 u_7 u_4))

def gl_remainder {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_existence15 u_1 x_1 u_5 u_3 u_6 u_4 u_2)))))

def gl_shiftLeft {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) : Prop :=
  ((((gl_sequence u_1 u_2 u_3 u_4 u_6) ∧ (gl_sequence u_1 u_2 u_3 u_4 u_7)) ∧ (gl_implication7688 u_1 u_2 u_5 u_4 u_3 u_7)) ∧ (gl_implication7689 u_6 u_5 u_2 u_1 u_4 u_7))

def gl_shiftRight {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) : Prop :=
  ((((gl_sequence u_1 u_2 u_3 u_4 u_6) ∧ (gl_sequence u_1 u_2 u_3 u_4 u_7)) ∧ (gl_implication7954 u_5 u_2 u_1 u_4 u_3 u_7)) ∧ (gl_implication7955 u_6 u_5 u_2 u_7))

def gl_sumWord {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) : Prop :=
  ((((gl_sequence u_1 u_2 u_3 u_5 u_6) ∧ (gl_sequence u_1 u_2 u_3 u_5 u_7)) ∧ (gl_sequence u_1 u_2 u_3 u_5 u_9)) ∧ (gl_implication19810 u_6 u_7 u_8 u_9 u_3 u_4))

def gl_termSeq {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) : Prop :=
  ((gl_sequence u_1 u_2 u_4 u_5 u_8) ∧ (gl_implication7081 u_8 u_3 u_6 u_7))

def gl_xnorWord {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) : Prop :=
  ((((gl_sequence u_1 u_2 u_3 u_5 u_6) ∧ (gl_sequence u_1 u_2 u_3 u_5 u_7)) ∧ (gl_sequence u_1 u_2 u_3 u_5 u_8)) ∧ (gl_implication7837 u_6 u_7 u_8 u_3 u_4))

def gl_and56 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLBinaryRelation α) (u_5 : GLSet α) (u_6 : GLTernaryRelation α) (u_7 : α) (u_8 : α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) (u_12 : GLBinaryRelation α) : Prop :=
  (((u_3 u_1 u_2) ∧ (u_4 u_1 u_1)) ∧ (gl_sumWord u_5 u_6 u_1 u_7 u_8 u_9 u_10 u_11 u_12))

def gl_andChain {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) : Prop :=
  (((gl_sequence u_1 u_3 u_4 u_6 u_7) ∧ (gl_existence43 u_6 u_2 u_1 u_3 u_4 u_8)) ∧ (gl_implication7676 u_7 u_8 u_2 u_4 u_5))

def gl_bez1 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_existence14 u_1 u_2 u_3 u_4 u_5 x_1 u_6)))))

def gl_bitWords {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) : Prop :=
  ((gl_bitWord u_1 u_2 u_3 u_4 u_5 u_6) ∧ (gl_bitWord u_1 u_2 u_3 u_4 u_5 u_7))

def gl_bsStage {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_shiftLeft u_1 u_2 u_3 u_5 u_6 u_8 x_1) → (¬ (gl_muxWord u_1 u_2 u_3 u_4 u_5 u_7 u_8 x_1 u_9)))))

def gl_existence16 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_remainder u_1 u_2 u_3 u_4 u_5 x_1)))))

def gl_existence22 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLBinaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : GLTernaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_EnumerationRelationSet1 u_1 u_2 x_1) → (¬ (gl_fold u_3 u_4 u_5 u_6 x_1 u_1 u_1 u_2)))))

def gl_existence26 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLSet α) (u_5 : GLBinaryRelation α) (u_6 : GLTernaryRelation α) (u_7 : GLTernaryRelation α) (u_8 : α) (u_9 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_appendToSequence u_1 u_2 u_3 x_1) → (¬ (gl_fold u_4 u_5 u_6 u_7 x_1 u_8 u_1 u_9)))))

def gl_existence33 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : α) (u_4 : GLBinaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : GLTernaryRelation α) (u_7 : α) (u_8 : α) (u_9 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_existence32 u_3 u_4 u_1 u_5 u_6 u_7 u_8 u_9 x_1)))))

def gl_existence39 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLBinaryRelation α) (u_5 : α) (u_6 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_fold u_1 u_2 u_3 u_3 u_4 u_5 u_6 x_1)))))

def gl_existence40 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLBinaryRelation α) (u_5 : GLTernaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_EnumerationRelationSet1 u_1 u_2 x_1) → (¬ (gl_fold u_3 u_4 u_5 u_5 x_1 u_1 u_1 u_2)))))

def gl_existence41 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : GLBinaryRelation α) (u_5 : GLBinaryRelation α) (u_6 : α) (u_7 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_limitSequence u_1 u_2 u_3 u_4 x_1) → (¬ (gl_fold u_1 u_5 u_2 u_2 x_1 u_6 u_3 u_7)))))

def gl_existence42 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLSet α) (u_5 : GLBinaryRelation α) (u_6 : GLTernaryRelation α) (u_7 : α) (u_8 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_appendToSequence u_1 u_2 u_3 x_1) → (¬ (gl_fold u_4 u_5 u_6 u_6 x_1 u_7 u_1 u_8)))))

def gl_existence47 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : α) (u_5 : GLBinaryRelation α) (u_6 : GLTernaryRelation α) (u_7 : GLTernaryRelation α) (u_8 : α) (u_9 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_existence46 x_1 u_3 u_4 u_5 u_6 u_7 u_8 u_9)))))

def gl_existence59 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : α) (u_10 : GLSet α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_existence58 x_1 u_3 u_4 u_5 u_6 u_7 u_8 u_9 u_10)))))

def gl_existence82 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : α) (u_4 : GLBinaryRelation α) (u_5 : GLSet α) (u_6 : GLTernaryRelation α) (u_7 : α) (u_8 : α) (u_9 : α) (u_10 : α) (u_11 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_existence81 u_3 u_4 u_5 u_6 u_7 u_8 u_9 u_10 x_1 u_11)))))

def gl_existence86 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_existence85 u_1 u_3 u_4 u_5 u_6 u_7 x_1 u_8 u_9)))))

def gl_fullAdder {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_xorGate u_1 u_2 u_3 u_4 x_1) → (¬ (gl_existence38 u_1 u_2 u_3 u_4 x_1 u_5 u_6 u_7)))))

def gl_generateWord {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) : Prop :=
  ((((gl_sequence u_1 u_3 u_4 u_6 u_7) ∧ (gl_sequence u_1 u_3 u_4 u_6 u_8)) ∧ (gl_existence43 u_6 u_2 u_1 u_3 u_4 u_9)) ∧ (gl_implication19786 u_7 u_8 u_2 u_9 u_4 u_5))

def gl_halfAdderChain {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) : Prop :=
  ((((gl_sequence u_1 u_3 u_4 u_6 u_7) ∧ (gl_sequence u_1 u_3 u_4 u_6 u_9)) ∧ (gl_implication7189 u_6 u_2 u_1 u_3 u_4 u_8)) ∧ (gl_implication7874 u_7 u_8 u_9 u_2 u_4 u_5))

def gl_implication19559 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLSet α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → ((gl_preorder u_2 u_3 u_4 x_1) → ((gl_strictOrder u_2 u_5 x_1 u_6) → (gl_loCell u_7 u_8 x_1 u_9 u_10 x_2)))))

def gl_implication19922 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) (u_8 : α) (u_9 : GLTernaryRelation α) : Prop :=
  ((gl_sequence u_1 u_2 u_3 u_4 u_5) → ((gl_sequence u_1 u_2 u_3 u_4 u_6) → ((gl_sequence u_1 u_2 u_3 u_4 u_7) → ((gl_agreeBelow u_1 u_2 u_8 u_5 u_7) → ((gl_carryStep u_2 u_9 u_8 u_5 u_6 u_7) → (gl_carrySpan u_1 u_2 u_9 u_3 u_4 u_8 u_5 u_6 u_7))))))

def gl_implication19938 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) (u_8 : GLTernaryRelation α) (u_9 : α) : Prop :=
  ((gl_sequence u_1 u_2 u_3 u_4 u_5) → ((gl_sequence u_1 u_2 u_3 u_4 u_6) → ((gl_sequence u_1 u_2 u_3 u_4 u_7) → ((gl_implication19937 u_5 u_6 u_1 u_8 u_9 u_2 u_7) → (gl_classSpan u_1 u_2 u_8 u_3 u_4 u_9 u_5 u_6 u_7)))))

def gl_implication19966 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLSet α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → ((gl_strictOrder u_2 u_3 x_1 u_4) → (gl_loCell u_5 u_6 x_1 u_7 u_8 x_2))))

def gl_implication20156 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) : Prop :=
  (∀ (x_1 : α), ((u_2 u_1 x_1) → (∀ (x_2 : α), ((u_3 u_1 x_2) → ((gl_xorGate u_4 u_5 x_1 x_2 u_6) → ((gl_andGate u_4 u_5 x_1 x_2 u_7) → (gl_pairAt u_4 u_5 u_1 u_2 u_3 u_7 u_6)))))))

def gl_implication33 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : GLBinaryRelation α) : Prop :=
  ((gl_NaturalNumbers u_1 u_2 u_3 u_4 u_5) → ((u_3 u_2 u_6) → ((u_3 u_6 u_7) → ((gl_identity u_1 u_8) → (gl_AnchorGauss u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8)))))

def gl_implication36 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : α) : Prop :=
  ((gl_NaturalNumbers u_1 u_2 u_3 u_4 u_5) → ((u_3 u_2 u_6) → (gl_AnchorPeano u_1 u_2 u_3 u_4 u_5 u_6)))

def gl_implication66 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLSet α) (u_6 : GLBinaryRelation α) (u_7 : α) (u_8 : GLBinaryRelation α) (u_9 : GLTernaryRelation α) : Prop :=
  ((gl_interval u_1 u_2 u_3 u_4 u_5) → ((gl_existence2 u_5 u_1 u_3 u_6 u_4 u_7 u_8 u_9) → (gl_fold u_1 u_8 u_2 u_9 u_6 u_3 u_4 u_7)))

def gl_implication67 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : GLSet α), ((gl_interval u_1 u_2 u_3 u_4 x_1) → (∀ (x_2 : GLBinaryRelation α), ((gl_fXY x_2 x_1 u_1) → ((gl_implication58 u_3 u_5 x_2) → ((x_2 u_4 u_6) → ((gl_implication59 x_1 u_7 x_2 u_5 u_8) → (gl_fold u_1 u_7 u_2 u_8 u_5 u_3 u_4 u_6))))))))

def gl_implication7082 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) (u_6 : GLTernaryRelation α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) : Prop :=
  ((gl_sequence u_1 u_2 u_3 u_4 u_5) → ((gl_implication7081 u_5 u_6 u_7 u_8) → (gl_termSeq u_1 u_2 u_6 u_3 u_4 u_7 u_8 u_5)))

def gl_implication7086 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : α) : Prop :=
  (∀ (x_1 : GLBinaryRelation α), ((gl_termSeq u_1 u_2 u_3 u_4 u_5 u_6 u_7 x_1) → (¬ (gl_fold u_1 u_8 u_2 u_2 x_1 u_4 u_5 u_9))))

def gl_implication7684 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) (u_6 : α) : Prop :=
  ((gl_sequence u_1 u_2 u_3 u_4 u_5) → ((gl_bitSeq u_1 u_2 u_6 u_5) → (gl_bitWord u_1 u_2 u_3 u_6 u_4 u_5)))

def gl_implication7690 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) (u_6 : GLBinaryRelation α) (u_7 : α) : Prop :=
  ((gl_sequence u_1 u_2 u_3 u_4 u_5) → ((gl_sequence u_1 u_2 u_3 u_4 u_6) → ((gl_implication7688 u_1 u_2 u_7 u_4 u_3 u_6) → ((gl_implication7689 u_5 u_7 u_2 u_1 u_4 u_6) → (gl_shiftLeft u_1 u_2 u_3 u_4 u_7 u_5 u_6)))))

def gl_placeVal {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_termSeq u_1 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (gl_fold u_1 u_2 u_3 u_3 x_1 u_5 u_6 u_9)))))

def gl_primeFactorSeq {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLBinaryRelation α) (u_10 : α) : Prop :=
  ((((gl_sequence u_1 u_3 u_5 u_8 u_9) ∧ (gl_primeseq u_1 u_3 u_4 u_6 u_7 u_9)) ∧ (gl_ordered u_1 u_3 u_9)) ∧ (gl_fold u_1 u_2 u_3 u_4 u_9 u_5 u_8 u_10))

def gl_propagateWord {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) : Prop :=
  ((((gl_sequence u_1 u_3 u_4 u_6 u_7) ∧ (gl_sequence u_1 u_3 u_4 u_6 u_8)) ∧ (gl_existence43 u_6 u_2 u_1 u_3 u_4 u_9)) ∧ (gl_implication19796 u_7 u_8 u_2 u_9 u_4 u_5))

def gl_sumAt {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : GLBinaryRelation α) (u_5 : GLBinaryRelation α) (u_6 : GLBinaryRelation α) (u_7 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_4 u_3 x_1) → (¬ (gl_existence139 u_3 u_5 u_6 u_1 u_2 x_1 u_7)))))

def gl_weights {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_8 x_1) → (¬ (gl_pow2Seq u_1 u_2 u_3 u_4 u_5 u_6 u_7 x_1 u_9)))))

def gl_adderLaw {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) (u_12 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_8 u_9 x_1) → (∀ (x_2 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_8 u_10 x_2) → (∀ (x_3 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_8 u_12 x_3) → (∀ (x_4 : α), ((u_8 u_7 x_4) → (∀ (x_5 : α), ((u_11 u_5 x_5) → (∀ (x_6 : α), ((u_11 u_7 x_6) → (gl_adderEq u_3 u_4 x_1 x_2 x_5 x_3 x_6 x_4)))))))))))))

def gl_and44 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) : Prop :=
  ((gl_andChain u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8) ∧ (u_8 u_4 u_5))

def gl_bsStageBy {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : α) (u_10 : α) (u_11 : GLBinaryRelation α) (u_12 : GLBinaryRelation α) : Prop :=
  (((gl_bsStage u_1 u_2 u_4 u_5 u_7 u_8 u_9 u_11 u_12) ∧ (gl_strictOrder u_1 u_2 u_9 u_6)) ∧ (u_3 u_9 u_8 u_10))

def gl_chainLaw {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_8 u_9 x_1) → (∀ (x_2 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_8 u_11 x_2) → (∀ (x_3 : α), ((u_8 u_7 x_3) → (∀ (x_4 : α), ((u_10 u_5 x_4) → (∀ (x_5 : α), ((u_10 u_7 x_5) → (gl_incEq u_3 u_4 x_1 x_4 x_2 x_5 x_3)))))))))))

def gl_complLaw {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_8 u_9 x_1) → (∀ (x_2 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_8 u_10 x_2) → (∀ (x_3 : α), ((u_8 u_7 x_3) → (gl_sumSucc u_2 u_3 x_1 x_2 x_3)))))))

def gl_existence17 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) (u_6 : GLTernaryRelation α) (u_7 : α) (u_8 : α) (u_9 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_sequence u_1 u_2 u_3 u_4 x_1) → (¬ (gl_primeFactorSeq u_1 u_5 u_2 u_6 u_3 u_7 u_8 u_4 x_1 u_9)))))

def gl_existence34 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : α) (u_5 : GLBinaryRelation α) (u_6 : GLTernaryRelation α) (u_7 : GLTernaryRelation α) (u_8 : α) (u_9 : α) (u_10 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_existence33 x_1 u_3 u_4 u_5 u_6 u_7 u_8 u_9 u_10)))))

def gl_existence48 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (gl_existence47 u_6 u_2 u_7 u_5 u_9 u_3 u_4 u_10 x_1)))))

def gl_existence51 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (gl_existence50 u_6 u_2 u_7 u_3 u_9 x_1)))))

def gl_existence54 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : α) (u_11 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (gl_existence53 u_6 u_2 u_7 u_9 u_3 u_4 u_10 u_11 x_1)))))

def gl_existence60 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : GLBinaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : GLTernaryRelation α) (u_7 : α) (u_8 : α) (u_9 : α) (u_10 : GLSet α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_existence59 u_1 u_3 u_4 u_5 u_6 u_7 x_1 u_8 u_9 u_10)))))

def gl_existence63 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_fullAdder u_3 u_4 u_5 u_6 u_7 u_8 x_1)))))

def gl_existence69 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (gl_preorder u_1 u_3 u_9 x_1)))))

def gl_existence70 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (gl_strictOrder u_1 u_3 u_9 x_1)))))

def gl_existence74 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : α) (u_10 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (u_3 u_9 u_10 x_1)))))

def gl_existence78 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : α) (u_10 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (gl_existence77 u_6 u_2 u_7 u_3 u_9 u_10 x_1)))))

def gl_existence80 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1)))))

def gl_existence83 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : α) (u_5 : GLBinaryRelation α) (u_6 : GLSet α) (u_7 : GLTernaryRelation α) (u_8 : α) (u_9 : α) (u_10 : α) (u_11 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_existence82 u_1 u_3 u_4 u_5 u_6 u_7 u_8 u_9 u_10 x_1 u_11)))))

def gl_existence87 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : α) (u_4 : GLBinaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_existence86 u_3 u_4 u_2 u_5 u_6 u_7 x_1 u_8 u_9)))))

def gl_faC {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_fullAdder u_2 u_3 u_4 u_5 u_6 x_1 u_7)))))

def gl_faY {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_fullAdder u_2 u_3 u_4 u_5 u_6 u_7 x_1)))))

def gl_implication20205 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : α) (u_3 : α) (u_4 : GLBinaryRelation α) (u_5 : GLBinaryRelation α) (u_6 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → (gl_sumAt u_2 u_3 x_1 u_4 u_5 u_6 x_2)))

def gl_implication6565 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((u_1 x_2) → ((gl_or14 u_1 u_2 u_3 u_4 u_5 x_1 u_6 x_2) → (gl_bez1 u_1 u_2 u_3 u_4 u_5 u_6))))))

def gl_implication6620 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) (u_6 : GLTernaryRelation α) (u_7 : α) (u_8 : α) (u_9 : GLBinaryRelation α) (u_10 : α) : Prop :=
  ((gl_sequence u_1 u_2 u_3 u_4 u_5) → ((gl_primeseq u_1 u_2 u_6 u_7 u_8 u_5) → ((gl_ordered u_1 u_2 u_5) → ((gl_fold u_1 u_9 u_2 u_6 u_5 u_3 u_4 u_10) → (gl_primeFactorSeq u_1 u_9 u_2 u_6 u_3 u_7 u_8 u_4 u_5 u_10)))))

def gl_implication6785 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((u_1 x_2) → (∀ (x_3 : α), ((u_1 x_3) → ((u_3 x_2 u_2 x_3) → ((u_5 x_3 x_1 u_4) → ((gl_strictOrder u_1 u_5 x_1 u_2) → (gl_existence16 u_1 u_5 u_3 u_4 u_2))))))))))

def gl_implication6786 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : GLTernaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((u_1 x_2) → (∀ (x_3 : α), ((u_1 x_3) → ((u_3 x_2 u_2 x_3) → ((u_5 x_3 x_1 u_4) → ((gl_preorder u_1 u_5 x_1 u_2) → ((¬ (x_1 = u_2)) → (gl_existence16 u_1 u_5 u_3 u_4 u_2)))))))))))

def gl_implication7088 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : α) : Prop :=
  (∀ (x_1 : GLBinaryRelation α), ((gl_termSeq u_1 u_2 u_3 u_4 u_5 u_6 u_7 x_1) → ((gl_fold u_1 u_8 u_2 u_2 x_1 u_4 u_5 u_9) → (gl_placeVal u_1 u_8 u_2 u_3 u_4 u_5 u_6 u_7 u_9))))

def gl_implication7175 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) : Prop :=
  (∀ (x_1 : α), ((gl_xorGate u_1 u_2 u_3 u_4 x_1) → (∀ (x_2 : α), ((gl_andGate u_1 u_2 u_3 u_4 x_2) → (∀ (x_3 : α), ((gl_andGate u_1 u_2 x_1 u_5 x_3) → ((gl_xorGate u_1 u_2 x_1 u_5 u_6) → ((gl_orGate u_1 u_2 x_2 x_3 u_7) → (gl_fullAdder u_1 u_2 u_3 u_4 u_5 u_6 u_7)))))))))

def gl_implication7190 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : GLBinaryRelation α) (u_5 : GLBinaryRelation α) (u_6 : α) (u_7 : α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → (∀ (x_3 : α), ((u_2 x_1 x_3) → (∀ (x_4 : α), ((u_3 x_1 x_4) → (∀ (x_5 : α), ((u_4 x_1 x_5) → (∀ (x_6 : α), ((u_5 x_1 x_6) → (∀ (x_7 : α), ((u_3 x_6 x_7) → (gl_fullAdder u_6 u_7 x_2 x_3 x_4 x_5 x_7)))))))))))))

def gl_implication7455 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) (u_6 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : GLSet α), ((gl_interval u_1 u_2 u_3 u_4 x_2) → (∀ (x_3 : GLBinaryRelation α), ((gl_fXY x_3 x_2 u_1) → ((gl_implication58 u_3 u_5 x_3) → ((x_3 u_4 x_1) → ((gl_implication59 x_2 u_6 x_3 u_5 u_2) → (gl_existence39 u_1 u_6 u_2 u_5 u_3 u_4))))))))))

def gl_implication8153 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_9 x_1))))

def gl_incrementer {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) : Prop :=
  ((gl_halfAdderChain u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9) ∧ (u_8 u_4 u_5))

def gl_shifter {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) (u_12 : GLBinaryRelation α) : Prop :=
  ((gl_shiftLeft u_1 u_3 u_5 u_8 u_9 u_11 u_12) ∧ (gl_weights u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_10))

def gl_shifterR {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) (u_12 : GLBinaryRelation α) : Prop :=
  ((gl_shiftRight u_1 u_3 u_5 u_8 u_9 u_11 u_12) ∧ (gl_weights u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_10))

def gl_shlEq {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_7 u_9 u_11 x_1) → (∀ (x_2 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_9 u_10 x_2) → (∀ (x_3 : α), ((u_9 u_8 x_3) → (u_4 x_3 x_2 x_1)))))))

def gl_shlFull {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) (u_12 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_9 u_11 x_1) → (∀ (x_2 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_9 u_10 x_2) → (∀ (x_3 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_9 u_12 x_3) → (∀ (x_4 : α), ((u_9 u_8 x_4) → (∀ (x_5 : α), ((u_9 u_7 x_5) → (gl_shlSplitEq u_3 u_4 x_1 x_5 x_3 x_4 x_2)))))))))))

def gl_shlInv {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_3 u_7 u_8 x_1) → ((gl_preorder u_1 u_3 x_1 u_6) → (∀ (x_2 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 x_1 u_9 u_11 x_2) → (∀ (x_3 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_7 u_9 u_10 x_3) → (∀ (x_4 : α), ((u_9 u_8 x_4) → (u_4 x_4 x_3 x_2))))))))))

def gl_shrEq {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) (u_12 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_7 u_10 u_11 x_1) → (∀ (x_2 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_10 u_12 x_2) → (∀ (x_3 : α), ((u_10 u_8 x_3) → (gl_mac u_3 u_4 u_9 x_3 x_2 x_1)))))))

def gl_shrInv {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) (u_12 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_3 u_7 u_8 x_1) → ((gl_preorder u_1 u_3 x_1 u_6) → (∀ (x_2 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 x_1 u_10 u_11 x_2) → (∀ (x_3 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_7 u_10 u_12 x_3) → (∀ (x_4 : α), ((u_10 u_8 x_4) → (gl_mac u_3 u_4 u_9 x_4 x_3 x_2))))))))))

def gl_sumAtOut {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_sumAt u_2 u_3 u_4 u_5 u_6 u_7 x_1)))))

def gl_tailEq {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_7 u_8 u_9 x_1) → (gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_8 u_9 x_1)))

def gl_tailInv {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_3 u_7 u_8 x_1) → ((gl_preorder u_1 u_3 x_1 u_6) → (∀ (x_2 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 x_1 u_9 u_10 x_2) → (gl_placeVal u_1 u_2 u_3 u_4 u_5 u_7 u_9 u_10 x_2))))))

def gl_valBound {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (gl_existence68 u_6 u_2 u_7 u_1 u_3 x_1)))))

def gl_valBoundLaw {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_8 u_9 x_1) → (∀ (x_2 : α), ((u_8 u_7 x_2) → (gl_strictOrder u_1 u_3 x_1 x_2)))))

def gl_valEq {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_9 x_1)))))

def gl_valStep {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_8 u_9 x_1) → (¬ (gl_existence73 u_7 u_9 u_8 u_3 u_4 x_1 u_10)))))

def gl_valStepLaw {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : α) : Prop :=
  (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_8 u_9 x_1) → (∀ (x_2 : α), ((u_9 u_7 x_2) → (∀ (x_3 : α), ((u_8 u_7 x_3) → (gl_mac u_3 u_4 x_1 x_2 x_3 u_10)))))))

def gl_valSumLaw {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (∀ (x_2 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_9 x_2) → (∀ (x_3 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_10 x_3) → (u_3 x_1 x_2 x_3)))))))

def gl_valSumTopLaw {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_8 u_9 x_1) → (∀ (x_2 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_8 u_10 x_2) → (∀ (x_3 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_8 u_11 x_3) → (∀ (x_4 : α), ((u_8 u_7 x_4) → (gl_sumEq u_3 x_1 x_2 x_3 x_4)))))))))

def gl_valZero {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (x_1 = u_5)))

def gl_carryCol {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) (u_8 : α) : Prop :=
  (∀ (x_1 : α), ((u_5 u_4 x_1) → (∀ (x_2 : α), ((u_6 u_4 x_2) → (∀ (x_3 : α), ((u_7 u_4 x_3) → (gl_faC u_1 u_2 u_3 x_1 x_2 x_3 u_8)))))))

def gl_carryLaw {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_5 x_1 x_2) → (∀ (x_3 : α), ((u_6 x_1 x_3) → (∀ (x_4 : α), ((u_7 x_1 x_4) → (∀ (x_5 : α), ((u_2 x_1 x_5) → (∀ (x_6 : α), ((u_7 x_5 x_6) → (gl_faC u_1 u_3 u_4 x_2 x_3 x_4 x_6)))))))))))

def gl_chainSpec {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (gl_existence48 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_10 u_9 x_1)))))

def gl_complSpec {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (gl_existence51 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_9 x_1)))))

def gl_eqComparator {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_xnorWord u_1 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (gl_and44 u_1 u_2 u_3 u_4 u_5 u_6 x_1 u_9)))))

def gl_existence112 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLSet α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_faC u_3 u_4 u_5 u_6 u_7 x_1 u_8)))))

def gl_existence18 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : GLBinaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_existence17 u_1 u_2 u_3 x_1 u_4 u_5 u_6 u_7 u_8)))))

def gl_existence35 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : α) (u_11 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (gl_existence34 u_6 u_2 u_7 u_5 u_9 u_3 u_4 u_10 u_11 x_1)))))

def gl_existence61 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : GLBinaryRelation α) (u_5 : GLBinaryRelation α) (u_6 : GLTernaryRelation α) (u_7 : GLTernaryRelation α) (u_8 : α) (u_9 : α) (u_10 : GLSet α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_existence60 u_1 u_3 u_4 u_5 u_6 u_7 u_8 u_9 x_1 u_10)))))

def gl_existence64 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_existence63 x_1 u_3 u_4 u_5 u_6 u_7 u_8 u_9)))))

def gl_existence75 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (gl_existence74 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_9 u_10 x_1)))))

def gl_existence79 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (gl_existence78 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_9 u_10 x_1)))))

def gl_existence88 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_existence87 u_1 u_3 u_4 u_2 u_5 u_6 x_1 u_7 u_8)))))

def gl_faCOut {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_faC u_1 u_2 u_3 u_4 u_5 u_6 x_1)))))

def gl_faX {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_faY u_1 u_2 u_3 u_4 u_5 u_6 x_1)))))

def gl_finCell {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : α) (u_4 : GLTernaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) (u_12 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_4 x_1 u_6 u_8) → (¬ (gl_existence83 u_8 u_9 u_10 x_1 u_11 u_1 u_5 u_7 u_2 u_3 u_12)))))

def gl_implication19275 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (gl_existence80 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8))))

def gl_implication19959 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((gl_xorGate u_2 u_3 u_4 u_5 x_2) → (∀ (x_3 : α), ((gl_andGate u_2 u_3 u_4 u_5 x_3) → (∀ (x_4 : α), ((gl_andGate u_2 u_3 x_2 u_6 x_4) → ((gl_xorGate u_2 u_3 x_2 u_6 u_7) → ((gl_orGate u_2 u_3 x_3 x_4 x_1) → (gl_faY u_1 u_2 u_3 u_4 u_5 u_6 u_7)))))))))))

def gl_implication20198 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLBinaryRelation α) (u_5 : GLBinaryRelation α) (u_6 : α) (u_7 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((u_3 u_2 x_2) → (∀ (x_3 : α), ((u_4 u_2 x_3) → (∀ (x_4 : α), ((u_5 u_2 x_4) → ((gl_sumBit u_6 u_7 x_2 x_3 x_4 x_1) → (gl_sumAtOut u_1 u_6 u_7 u_2 u_3 u_4 u_5))))))))))

def gl_implication8142 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (∀ (x_2 : α), ((u_2 u_6 x_2) → (∀ (x_3 : α), ((u_7 x_2 x_3) → ((gl_strictOrder u_1 u_3 x_1 x_3) → (gl_valBound u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8))))))))

def gl_implication8302 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : α) (u_10 : α) : Prop :=
  (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (∀ (x_2 : α), ((u_8 u_9 x_2) → (∀ (x_3 : α), ((u_7 u_9 x_3) → (∀ (x_4 : α), ((gl_mac u_3 u_4 x_1 x_2 x_3 x_4) → ((x_4 = u_10) → (gl_valStep u_1 u_2 u_3 u_4 u_5 u_6 u_9 u_7 u_8 u_10))))))))))

def gl_incSpec {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_7 u_8 u_9 x_1) → (¬ (gl_existence54 u_1 u_2 u_3 u_4 u_5 u_7 u_8 u_11 u_10 x_1 u_6)))))

def gl_rippleCarry {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) : Prop :=
  (((((gl_sequence u_1 u_3 u_4 u_6 u_7) ∧ (gl_sequence u_1 u_3 u_4 u_6 u_8)) ∧ (gl_sequence u_1 u_3 u_4 u_6 u_10)) ∧ (gl_implication7189 u_6 u_2 u_1 u_3 u_4 u_9)) ∧ (gl_implication7190 u_7 u_8 u_9 u_10 u_2 u_4 u_5))

def gl_sumRun {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) : Prop :=
  ((gl_sequence u_1 u_2 u_3 u_5 u_9) ∧ (gl_implication20205 u_9 u_3 u_4 u_6 u_7 u_8))

def gl_valLe {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (gl_existence69 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_9 x_1)))))

def gl_valLt {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (gl_existence70 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_9 x_1)))))

def gl_and45 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) : Prop :=
  ((gl_rippleCarry u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9 u_10) ∧ (u_9 u_4 u_5))

def gl_carryRun {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : α) (u_11 : GLBinaryRelation α) : Prop :=
  ((((gl_sequence u_1 u_3 u_4 u_7 u_11) ∧ (u_11 u_4 u_10)) ∧ (gl_bitSeq u_1 u_3 u_6 u_11)) ∧ (gl_carryLaw u_1 u_2 u_4 u_5 u_8 u_9 u_11))

def gl_existence113 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : GLSet α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_existence112 u_1 u_3 u_4 u_5 u_6 u_7 x_1 u_8)))))

def gl_existence137 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_rippleCarry u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9 x_1) → (¬ (x_1 u_6 u_10)))))

def gl_existence140 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_EnumerationRelationSet1 u_1 u_2 x_1) → (¬ (gl_sumRun u_3 u_4 u_1 u_5 u_1 u_6 u_7 u_8 x_1)))))

def gl_existence141 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLSet α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_appendToSequence u_1 u_2 u_3 x_1) → (¬ (gl_sumRun u_4 u_5 u_6 u_7 u_1 u_8 u_9 u_10 x_1)))))

def gl_existence36 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (gl_existence35 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_9 u_10 u_11 x_1)))))

def gl_existence62 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (gl_existence61 u_6 u_9 u_8 u_2 u_7 u_3 u_4 u_10 x_1 u_1)))))

def gl_existence65 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_existence64 u_1 u_3 u_2 u_4 u_5 u_6 u_7 x_1 u_8)))))

def gl_hiCell {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) (u_8 : α) (u_9 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_3 x_1 u_4 u_5) → (¬ (gl_existence88 u_5 u_6 u_7 x_1 u_1 u_2 u_8 u_9)))))

def gl_implication19528 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLSet α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → ((gl_lowerInClass u_2 u_3 u_4 u_5 u_6 x_1) → (gl_finCell u_2 u_7 u_8 u_3 u_4 u_5 u_6 x_1 u_9 u_10 u_11 x_2))))

def gl_implication19953 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((u_1 x_2) → ((gl_fullAdder u_2 u_3 u_4 u_5 u_6 x_2 x_1) → (gl_faCOut u_1 u_2 u_3 u_4 u_5 u_6))))))

def gl_implication19965 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((u_1 x_2) → (∀ (x_3 : α), ((gl_xorGate u_2 u_3 u_4 u_5 x_3) → (∀ (x_4 : α), ((gl_andGate u_2 u_3 u_4 u_5 x_4) → (∀ (x_5 : α), ((gl_andGate u_2 u_3 x_3 u_6 x_5) → ((gl_xorGate u_2 u_3 x_3 u_6 x_1) → ((gl_orGate u_2 u_3 x_4 x_5 x_2) → (gl_faX u_1 u_2 u_3 u_4 u_5 u_6)))))))))))))

def gl_implication20206 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) : Prop :=
  ((gl_sequence u_1 u_2 u_3 u_4 u_5) → ((gl_implication20205 u_5 u_3 u_6 u_7 u_8 u_9) → (gl_sumRun u_1 u_2 u_3 u_6 u_4 u_7 u_8 u_9 u_5)))

def gl_implication6803 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : GLBinaryRelation α), ((gl_sequence u_1 u_2 u_3 x_1 x_2) → ((gl_primeseq u_1 u_2 u_4 u_5 u_6 x_2) → ((gl_ordered u_1 u_2 x_2) → ((gl_fold u_1 u_7 u_2 u_4 x_2 u_3 x_1 u_8) → (gl_existence18 u_1 u_2 u_3 u_7 u_4 u_5 u_6 u_8))))))))

def gl_implication7191 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : α) : Prop :=
  ((gl_sequence u_1 u_2 u_3 u_4 u_5) → ((gl_sequence u_1 u_2 u_3 u_4 u_6) → ((gl_sequence u_1 u_2 u_3 u_4 u_7) → ((gl_implication7189 u_4 u_8 u_1 u_2 u_3 u_9) → ((gl_implication7190 u_5 u_6 u_9 u_7 u_8 u_3 u_10) → (gl_rippleCarry u_1 u_8 u_2 u_3 u_10 u_4 u_5 u_6 u_9 u_7))))))

def gl_implication7791 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (∀ (x_2 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_9 x_2) → (∀ (x_3 : α), ((u_2 u_6 x_3) → (∀ (x_4 : α), ((u_7 x_3 x_4) → (∀ (x_5 : α), ((u_10 u_5 x_5) → (∀ (x_6 : α), ((u_10 x_3 x_6) → ((gl_incEq u_3 u_4 x_1 x_5 x_2 x_6 x_4) → (gl_chainSpec u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_10 u_9))))))))))))))

def gl_implication7820 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (∀ (x_2 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_9 x_2) → (∀ (x_3 : α), ((u_2 u_6 x_3) → (∀ (x_4 : α), ((u_7 x_3 x_4) → ((gl_sumSucc u_2 u_3 x_1 x_2 x_4) → (gl_complSpec u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9))))))))))

def gl_implication7821 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (∀ (x_2 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_9 x_2) → (∀ (x_3 : α), ((u_2 u_6 x_3) → (∀ (x_4 : α), ((u_7 x_3 x_4) → (∀ (x_5 : α), ((u_3 x_1 x_2 x_5) → ((u_2 x_5 x_4) → (gl_complSpec u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9))))))))))))

def gl_implication7904 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : α) : Prop :=
  (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (∀ (x_2 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_9 x_2) → (∀ (x_3 : α), ((u_2 u_6 x_3) → (∀ (x_4 : α), ((u_7 x_3 x_4) → (∀ (x_5 : α), ((u_10 x_3 x_5) → ((gl_incEq u_3 u_4 x_1 u_11 x_2 x_5 x_4) → (gl_incSpec u_1 u_2 u_3 u_4 u_5 u_11 u_6 u_7 u_8 u_10 u_9))))))))))))

def gl_implication8197 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (∀ (x_2 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_9 x_2) → (∀ (x_3 : α), ((u_1 x_3) → ((u_3 x_1 x_3 x_2) → (gl_valLe u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9))))))))

def gl_implication8247 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (∀ (x_2 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_9 x_2) → ((gl_strictOrder u_1 u_3 x_1 x_2) → (gl_valLt u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9))))))

def gl_sumTop {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_sumRun u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (x_1 u_5 u_9)))))

def gl_valSum {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (gl_existence75 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_9 u_10 x_1)))))

def gl_valSumTop {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (gl_existence79 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_9 u_10 x_1)))))

def gl_adderFrame {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : α) (u_12 : GLBinaryRelation α) : Prop :=
  (((gl_bitWords u_1 u_3 u_4 u_6 u_7 u_9 u_10) ∧ (u_2 u_7 u_8)) ∧ (gl_carryRun u_1 u_2 u_3 u_4 u_5 u_6 u_8 u_9 u_10 u_11 u_12))

def gl_adderSpec {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (gl_existence36 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_9 u_11 u_10 x_1)))))

def gl_carryAt {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) (u_8 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_5 u_4 x_1) → (¬ (gl_existence113 u_4 u_6 u_7 u_1 u_2 u_3 x_1 u_8)))))

def gl_carryInto {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : α) (u_11 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_carryRun u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9 u_10 x_1) → (¬ (x_1 u_7 u_11)))))

def gl_downLevel {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) (u_12 : GLBinaryRelation α) : Prop :=
  ((((((gl_sequence u_1 u_2 u_4 u_6 u_9) ∧ (gl_sequence u_1 u_2 u_4 u_6 u_10)) ∧ (gl_sequence u_1 u_2 u_4 u_6 u_11)) ∧ (gl_sequence u_1 u_2 u_4 u_6 u_12)) ∧ (gl_classCarry u_1 u_3 u_8 u_12 u_11)) ∧ (gl_implication19528 u_12 u_1 u_2 u_3 u_7 u_8 u_4 u_5 u_9 u_10 u_11))

def gl_existence142 {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLSet α) (u_5 : GLBinaryRelation α) (u_6 : GLTernaryRelation α) (u_7 : α) (u_8 : α) (u_9 : α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) (u_12 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_appendToSequence u_1 u_2 u_3 x_1) → (¬ (gl_carryRun u_4 u_5 u_6 u_7 u_8 u_9 u_1 u_10 u_11 u_12 x_1)))))

def gl_existence66 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : GLBinaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_1 x_1) → (¬ (gl_existence65 u_1 u_3 u_4 u_5 u_6 u_7 x_1 u_8)))))

def gl_implication19463 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) (u_6 : α) (u_7 : α) (u_8 : GLBinaryRelation α) (u_9 : α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) : Prop :=
  ((gl_sequence u_1 u_2 u_3 u_4 u_5) → ((u_5 u_3 u_6) → ((gl_bitSeq u_1 u_2 u_7 u_5) → ((gl_carryLaw u_1 u_8 u_3 u_9 u_10 u_11 u_5) → (gl_carryRun u_1 u_8 u_2 u_3 u_9 u_7 u_4 u_10 u_11 u_6 u_5)))))

def gl_implication19599 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLBinaryRelation α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : GLTernaryRelation α) (u_7 : α) (u_8 : α) (u_9 : α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → (∀ (x_3 : α), ((u_2 x_1 x_3) → ((gl_preorder u_3 u_4 u_5 x_1) → ((gl_preorder u_3 u_6 u_7 x_1) → (gl_hiCell u_8 u_9 u_6 u_7 x_1 u_10 u_11 x_2 x_3)))))))

def gl_implication19915 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : α) (u_11 : α) : Prop :=
  (∀ (x_1 : GLBinaryRelation α), ((gl_carryRun u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9 u_10 x_1) → (¬ (x_1 u_7 u_11))))

def gl_implication19968 {α : Type u} (u_1 : GLBinaryRelation α) (u_2 : GLBinaryRelation α) (u_3 : GLSet α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α) (x_2 : α), ((u_1 x_1 x_2) → (∀ (x_3 : α), ((u_2 x_1 x_3) → ((gl_preorder u_3 u_4 u_5 x_1) → (gl_hiCell u_6 u_7 u_4 u_5 x_1 u_8 u_9 x_2 x_3))))))

def gl_implication8340 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (∀ (x_2 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_9 x_2) → (∀ (x_3 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_10 x_3) → ((u_3 x_1 x_2 x_3) → (gl_valSum u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9 u_10))))))))

def gl_implication8411 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (∀ (x_2 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_9 x_2) → (∀ (x_3 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_10 x_3) → (∀ (x_4 : α), ((u_2 u_6 x_4) → (∀ (x_5 : α), ((u_7 x_4 x_5) → ((gl_sumEq u_3 x_1 x_2 x_3 x_5) → (gl_valSumTop u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9 u_10))))))))))))

def gl_rcTop {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : α) (u_10 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((x_1 u_4 u_9) → (¬ (gl_existence137 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1 u_10)))))

def gl_signedLt {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (gl_existence62 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_9 u_8 x_1)))))

def gl_subtractor {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_notWord u_1 u_3 u_4 u_5 u_6 u_8 x_1) → (¬ (gl_and45 u_1 u_2 u_3 u_4 u_5 u_6 u_7 x_1 u_9 u_10)))))

def gl_sumOut {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_sumTop u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1)))))

def gl_bk1 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) (u_12 : GLBinaryRelation α) : Prop :=
  ((u_2 u_7 u_7 u_8) ∧ (gl_downLevel u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9 u_10 u_11 u_12))

def gl_carryAtOut {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : α) (u_4 : α) (u_5 : GLBinaryRelation α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_carryAt u_1 u_2 u_3 u_4 u_5 u_6 u_7 x_1)))))

def gl_cinOut {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_carryInto u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9 u_10 x_1)))))

def gl_classLevel {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) (u_12 : GLBinaryRelation α) : Prop :=
  (((((((gl_sequence u_1 u_2 u_4 u_6 u_9) ∧ (gl_sequence u_1 u_2 u_4 u_6 u_10)) ∧ (gl_sequence u_1 u_2 u_4 u_6 u_11)) ∧ (gl_sequence u_1 u_2 u_4 u_6 u_12)) ∧ (gl_implication19559 u_11 u_1 u_3 u_8 u_2 u_7 u_4 u_5 u_9 u_10)) ∧ (gl_implication19568 u_12 u_1 u_3 u_8 u_2 u_7 u_4 u_5 u_10)) ∧ (gl_implication19599 u_11 u_12 u_1 u_3 u_8 u_2 u_7 u_4 u_5 u_9 u_10))

def gl_implication19466 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) (u_8 : α) (u_9 : GLBinaryRelation α) (u_10 : α) (u_11 : α) (u_12 : GLBinaryRelation α) : Prop :=
  ((gl_bitWords u_1 u_2 u_3 u_4 u_5 u_6 u_7) → ((u_9 u_5 u_8) → ((gl_carryRun u_1 u_9 u_2 u_3 u_10 u_4 u_8 u_6 u_7 u_11 u_12) → (gl_adderFrame u_1 u_9 u_2 u_3 u_10 u_4 u_5 u_8 u_6 u_7 u_11 u_12))))

def gl_implication20222 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : GLBinaryRelation α), ((gl_sumRun u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_2) → ((x_2 u_5 x_1) → (gl_sumOut u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8))))))

def gl_implication7131 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (∀ (x_2 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_9 x_2) → (∀ (x_3 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_10 x_3) → (∀ (x_4 : α), ((u_2 u_6 x_4) → (∀ (x_5 : α), ((u_7 x_4 x_5) → (∀ (x_6 : α), ((u_11 u_5 x_6) → (∀ (x_7 : α), ((u_11 x_4 x_7) → ((gl_adderEq u_3 u_4 x_1 x_2 x_6 x_3 x_7 x_5) → (gl_adderSpec u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9 u_11 u_10))))))))))))))))

def gl_implication8074 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (∀ (x_2 : α), ((gl_placeVal u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_9 x_2) → (∀ (x_3 : α), ((u_8 u_6 x_3) → (∀ (x_4 : α), ((u_9 u_6 x_4) → (∀ (x_5 : α), ((u_2 u_6 x_5) → (∀ (x_6 : α), ((u_7 x_5 x_6) → (∀ (x_7 : α), ((gl_mac u_3 u_4 x_1 x_4 x_6 x_7) → (∀ (x_8 : α), ((gl_mac u_3 u_4 x_2 x_3 x_6 x_8) → ((gl_strictOrder u_1 u_3 x_7 x_8) → (gl_signedLt u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9))))))))))))))))))

def gl_prefixLevel {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) : Prop :=
  (((((((gl_sequence u_1 u_2 u_3 u_5 u_7) ∧ (gl_sequence u_1 u_2 u_3 u_5 u_8)) ∧ (gl_sequence u_1 u_2 u_3 u_5 u_9)) ∧ (gl_sequence u_1 u_2 u_3 u_5 u_10)) ∧ (gl_implication19966 u_9 u_1 u_2 u_6 u_3 u_4 u_7 u_8)) ∧ (gl_implication19967 u_10 u_1 u_2 u_6 u_3 u_4 u_8)) ∧ (gl_implication19968 u_9 u_10 u_1 u_2 u_6 u_3 u_4 u_7 u_8))

def gl_rcOut {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_rcTop u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9 x_1)))))

def gl_sumCell {α : Type u} (u_1 : α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : α) (u_5 : GLBinaryRelation α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) (u_8 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_5 u_4 x_1) → (¬ (gl_existence66 u_4 u_6 u_7 u_3 u_1 u_2 x_1 u_8)))))

def gl_and55 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : α) : Prop :=
  ((gl_prefixLevel u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9 u_10) ∧ (u_2 u_6 u_6 u_11))

def gl_existence89 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) (u_12 : α) (u_13 : GLBinaryRelation α) (u_14 : GLBinaryRelation α) (u_15 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_bk1 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9 u_10 u_11 x_1) → (¬ (gl_bk1 u_1 u_2 u_3 u_4 u_5 u_6 u_12 u_7 u_13 u_14 x_1 u_15)))))

def gl_implication19913 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : GLBinaryRelation α) (u_4 : GLBinaryRelation α) (u_5 : GLBinaryRelation α) (u_6 : α) (u_7 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : α), ((u_3 u_2 x_2) → (∀ (x_3 : α), ((u_4 u_2 x_3) → (∀ (x_4 : α), ((u_5 u_2 x_4) → ((gl_faC u_1 u_6 u_7 x_2 x_3 x_4 x_1) → (gl_carryAtOut u_1 u_6 u_7 u_2 u_3 u_4 u_5))))))))))

def gl_implication19932 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → ((gl_carryInto u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9 u_10 x_1) → (gl_cinOut u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9 u_10))))

def gl_implication19934 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : GLBinaryRelation α), ((gl_carryRun u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9 u_10 x_2) → ((x_2 u_7 x_1) → (gl_cinOut u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9 u_10))))))

def gl_implication20179 {α : Type u} (u_1 : GLSet α) (u_2 : α) (u_3 : α) (u_4 : GLBinaryRelation α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) : Prop :=
  (∀ (x_1 : α), ((u_1 x_1) → (∀ (x_2 : GLBinaryRelation α), ((x_2 u_2 u_3) → (∀ (x_3 : GLBinaryRelation α), ((gl_rippleCarry u_1 u_4 u_5 u_2 u_6 u_7 u_8 u_9 x_2 x_3) → ((x_3 u_7 x_1) → (gl_rcOut u_1 u_4 u_5 u_2 u_6 u_7 u_8 u_9 u_3))))))))

def gl_implication8125 {α : Type u} (u_1 : α) (u_2 : GLBinaryRelation α) (u_3 : GLBinaryRelation α) (u_4 : GLBinaryRelation α) (u_5 : GLBinaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) : Prop :=
  (∀ (x_1 : α), ((u_2 u_1 x_1) → (∀ (x_2 : α), ((u_3 u_1 x_2) → (∀ (x_3 : α), ((u_4 u_1 x_3) → (∀ (x_4 : α), ((u_5 u_1 x_4) → (∀ (x_5 : α), ((u_4 x_4 x_5) → ((gl_fullAdder u_6 u_7 x_1 x_2 x_3 u_8 x_5) → (gl_sumCell u_6 u_7 u_5 u_1 u_2 u_3 u_4 u_8))))))))))))

def gl_ks1 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : α) : Prop :=
  ((gl_prefixLevel u_1 u_2 u_3 u_4 u_5 u_4 u_6 u_7 u_8 u_9) ∧ (u_2 u_4 u_4 u_10))

def gl_existence114 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) (u_12 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_ks1 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1 u_9) → (¬ (gl_and55 u_1 u_2 u_3 u_4 u_5 u_9 u_8 x_1 u_10 u_11 u_12)))))

def gl_existence90 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) (u_12 : α) (u_13 : GLBinaryRelation α) (u_14 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_classLevel u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9 u_10 u_11 x_1) → (¬ (gl_existence89 u_1 u_2 u_3 u_4 u_5 u_6 u_8 u_12 u_11 x_1 u_13 u_7 u_9 u_10 u_14)))))

def gl_existence115 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) (u_8 : α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_sequence u_1 u_2 u_3 u_4 x_1) → (¬ (gl_existence114 u_1 u_2 u_3 u_5 u_4 u_6 u_7 x_1 u_8 u_9 u_10 u_11)))))

def gl_existence91 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : α) (u_12 : GLBinaryRelation α) (u_13 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_sequence u_1 u_2 u_3 u_4 x_1) → (¬ (gl_existence90 u_1 u_2 u_5 u_3 u_6 u_4 u_7 u_8 u_9 u_10 x_1 u_11 u_12 u_13)))))

def gl_bk2 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) (u_12 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_existence91 u_1 u_2 u_4 u_6 u_3 u_5 u_7 x_1 u_9 u_10 u_8 u_11 u_12)))))

def gl_ks2 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_existence115 u_1 u_2 u_3 u_5 u_4 u_6 u_7 x_1 u_8 u_9 u_10)))))

def gl_existence116 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) (u_12 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_ks2 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1 u_9) → (¬ (gl_and55 u_1 u_2 u_3 u_4 u_5 u_9 u_8 x_1 u_10 u_11 u_12)))))

def gl_existence92 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) (u_12 : α) (u_13 : GLBinaryRelation α) (u_14 : GLBinaryRelation α) (u_15 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_bk2 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9 u_10 u_11 x_1) → (¬ (gl_bk1 u_1 u_2 u_3 u_4 u_5 u_6 u_12 u_7 u_13 u_14 x_1 u_15)))))

def gl_existence117 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) (u_8 : α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_sequence u_1 u_2 u_3 u_4 x_1) → (¬ (gl_existence116 u_1 u_2 u_3 u_5 u_4 u_6 u_7 x_1 u_8 u_9 u_10 u_11)))))

def gl_existence93 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) (u_12 : α) (u_13 : GLBinaryRelation α) (u_14 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_classLevel u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9 u_10 u_11 x_1) → (¬ (gl_existence92 u_1 u_2 u_3 u_4 u_5 u_6 u_8 u_12 u_11 x_1 u_13 u_7 u_9 u_10 u_14)))))

def gl_existence94 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : α) (u_12 : GLBinaryRelation α) (u_13 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_sequence u_1 u_2 u_3 u_4 x_1) → (¬ (gl_existence93 u_1 u_2 u_5 u_3 u_6 u_4 u_7 u_8 u_9 u_10 x_1 u_11 u_12 u_13)))))

def gl_ks3 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_existence117 u_1 u_2 u_3 u_5 u_4 u_6 u_7 x_1 u_8 u_9 u_10)))))

def gl_bk3 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) (u_12 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_existence94 u_1 u_2 u_4 u_6 u_3 u_5 u_7 x_1 u_9 u_10 u_8 u_11 u_12)))))

def gl_existence118 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) (u_12 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_ks3 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1 u_9) → (¬ (gl_and55 u_1 u_2 u_3 u_4 u_5 u_9 u_8 x_1 u_10 u_11 u_12)))))

def gl_existence124 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : α) (u_10 : α) (u_11 : α) (u_12 : GLBinaryRelation α) (u_13 : GLBinaryRelation α) (u_14 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_ks3 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1 u_9) → (¬ (gl_and56 u_3 u_10 u_6 u_7 u_1 u_2 u_4 u_11 u_12 u_13 u_8 u_14)))))

def gl_and51 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : α) (u_12 : α) (u_13 : GLBinaryRelation α) (u_14 : GLBinaryRelation α) (u_15 : GLBinaryRelation α) : Prop :=
  ((((gl_bk3 u_1 u_2 u_3 u_4 u_5 u_6 u_5 u_7 u_8 u_9 u_8 u_10) ∧ (u_8 u_4 u_11)) ∧ (u_9 u_4 u_4)) ∧ (gl_sumWord u_1 u_2 u_4 u_5 u_12 u_13 u_14 u_10 u_15))

def gl_existence119 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) (u_8 : α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_sequence u_1 u_2 u_3 u_4 x_1) → (¬ (gl_existence118 u_1 u_2 u_3 u_5 u_4 u_6 u_7 x_1 u_8 u_9 u_10 u_11)))))

def gl_existence125 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) (u_12 : α) (u_13 : α) (u_14 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_propagateWord u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (gl_existence124 u_1 u_3 u_4 u_5 u_9 u_10 x_1 u_11 u_12 u_13 u_6 u_7 u_8 u_14)))))

def gl_existence95 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) (u_12 : α) (u_13 : GLBinaryRelation α) (u_14 : GLBinaryRelation α) (u_15 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_bk3 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9 u_10 u_11 x_1) → (¬ (gl_bk1 u_1 u_2 u_3 u_4 u_5 u_6 u_12 u_7 u_13 u_14 x_1 u_15)))))

def gl_existence104 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLTernaryRelation α) (u_10 : α) (u_11 : α) (u_12 : GLBinaryRelation α) (u_13 : GLBinaryRelation α) (u_14 : α) (u_15 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_propagateWord u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (gl_and51 u_1 u_3 u_9 u_4 u_5 u_10 u_11 u_12 x_1 u_13 u_14 u_6 u_7 u_8 u_15)))))

def gl_existence126 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : α) (u_10 : GLBinaryRelation α) (u_11 : α) (u_12 : α) (u_13 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_generateWord u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (gl_existence125 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9 x_1 u_10 u_11 u_12 u_13)))))

def gl_existence96 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) (u_12 : α) (u_13 : GLBinaryRelation α) (u_14 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_classLevel u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9 u_10 u_11 x_1) → (¬ (gl_existence95 u_1 u_2 u_3 u_4 u_5 u_6 u_8 u_12 u_11 x_1 u_13 u_7 u_9 u_10 u_14)))))

def gl_ks4 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_existence119 u_1 u_2 u_3 u_5 u_4 u_6 u_7 x_1 u_8 u_9 u_10)))))

def gl_existence105 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLTernaryRelation α) (u_10 : α) (u_11 : α) (u_12 : GLBinaryRelation α) (u_13 : α) (u_14 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_generateWord u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (gl_existence104 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9 u_10 u_11 x_1 u_12 u_13 u_14)))))

def gl_existence120 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) (u_12 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_ks4 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1 u_9) → (¬ (gl_and55 u_1 u_2 u_3 u_4 u_5 u_9 u_8 x_1 u_10 u_11 u_12)))))

def gl_existence127 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : α) (u_10 : α) (u_11 : α) (u_12 : GLBinaryRelation α) (u_13 : GLBinaryRelation α) (u_14 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_ks4 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1 u_9) → (¬ (gl_and56 u_3 u_10 u_6 u_7 u_1 u_2 u_4 u_11 u_12 u_13 u_8 u_14)))))

def gl_existence97 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : α) (u_12 : GLBinaryRelation α) (u_13 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_sequence u_1 u_2 u_3 u_4 x_1) → (¬ (gl_existence96 u_1 u_2 u_5 u_3 u_6 u_4 u_7 u_8 u_9 u_10 x_1 u_11 u_12 u_13)))))

def gl_ksAdder3 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) (u_12 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_6 x_1) → (¬ (gl_existence126 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1 u_10 u_12 u_9 u_11)))))

def gl_bk4 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) (u_12 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_existence97 u_1 u_2 u_4 u_6 u_3 u_5 u_7 x_1 u_9 u_10 u_8 u_11 u_12)))))

def gl_bkAdder3 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : α) (u_11 : GLBinaryRelation α) (u_12 : GLBinaryRelation α) (u_13 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_7 x_1) → (¬ (gl_existence105 u_1 u_2 u_3 u_5 u_6 u_7 u_8 u_9 u_4 x_1 u_13 u_11 u_10 u_12)))))

def gl_existence121 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) (u_8 : α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_sequence u_1 u_2 u_3 u_4 x_1) → (¬ (gl_existence120 u_1 u_2 u_3 u_5 u_4 u_6 u_7 x_1 u_8 u_9 u_10 u_11)))))

def gl_existence128 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) (u_12 : α) (u_13 : α) (u_14 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_propagateWord u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (gl_existence127 u_1 u_3 u_4 u_5 u_9 u_10 x_1 u_11 u_12 u_13 u_6 u_7 u_8 u_14)))))

def gl_and52 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : α) (u_12 : α) (u_13 : GLBinaryRelation α) (u_14 : GLBinaryRelation α) (u_15 : GLBinaryRelation α) : Prop :=
  ((((gl_bk4 u_1 u_2 u_3 u_4 u_5 u_6 u_5 u_7 u_8 u_9 u_8 u_10) ∧ (u_8 u_4 u_11)) ∧ (u_9 u_4 u_4)) ∧ (gl_sumWord u_1 u_2 u_4 u_5 u_12 u_13 u_14 u_10 u_15))

def gl_existence129 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : α) (u_10 : GLBinaryRelation α) (u_11 : α) (u_12 : α) (u_13 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_generateWord u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (gl_existence128 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9 x_1 u_10 u_11 u_12 u_13)))))

def gl_existence98 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) (u_12 : α) (u_13 : GLBinaryRelation α) (u_14 : GLBinaryRelation α) (u_15 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_bk4 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9 u_10 u_11 x_1) → (¬ (gl_bk1 u_1 u_2 u_3 u_4 u_5 u_6 u_12 u_7 u_13 u_14 x_1 u_15)))))

def gl_ks5 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_existence121 u_1 u_2 u_3 u_5 u_4 u_6 u_7 x_1 u_8 u_9 u_10)))))

def gl_existence106 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLTernaryRelation α) (u_10 : α) (u_11 : α) (u_12 : GLBinaryRelation α) (u_13 : GLBinaryRelation α) (u_14 : α) (u_15 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_propagateWord u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (gl_and52 u_1 u_3 u_9 u_4 u_5 u_10 u_11 u_12 x_1 u_13 u_14 u_6 u_7 u_8 u_15)))))

def gl_existence122 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) (u_12 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_ks5 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1 u_9) → (¬ (gl_and55 u_1 u_2 u_3 u_4 u_5 u_9 u_8 x_1 u_10 u_11 u_12)))))

def gl_existence130 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : α) (u_10 : α) (u_11 : α) (u_12 : GLBinaryRelation α) (u_13 : GLBinaryRelation α) (u_14 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_ks5 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1 u_9) → (¬ (gl_and56 u_3 u_10 u_6 u_7 u_1 u_2 u_4 u_11 u_12 u_13 u_8 u_14)))))

def gl_existence99 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) (u_12 : α) (u_13 : GLBinaryRelation α) (u_14 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_classLevel u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9 u_10 u_11 x_1) → (¬ (gl_existence98 u_1 u_2 u_3 u_4 u_5 u_6 u_8 u_12 u_11 x_1 u_13 u_7 u_9 u_10 u_14)))))

def gl_ksAdder4 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) (u_12 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_6 x_1) → (¬ (gl_existence129 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1 u_10 u_12 u_9 u_11)))))

def gl_existence100 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : α) (u_12 : GLBinaryRelation α) (u_13 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_sequence u_1 u_2 u_3 u_4 x_1) → (¬ (gl_existence99 u_1 u_2 u_5 u_3 u_6 u_4 u_7 u_8 u_9 u_10 x_1 u_11 u_12 u_13)))))

def gl_existence107 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLTernaryRelation α) (u_10 : α) (u_11 : α) (u_12 : GLBinaryRelation α) (u_13 : α) (u_14 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_generateWord u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (gl_existence106 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9 u_10 u_11 x_1 u_12 u_13 u_14)))))

def gl_existence123 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) (u_8 : α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_sequence u_1 u_2 u_3 u_4 x_1) → (¬ (gl_existence122 u_1 u_2 u_3 u_5 u_4 u_6 u_7 x_1 u_8 u_9 u_10 u_11)))))

def gl_existence131 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) (u_12 : α) (u_13 : α) (u_14 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_propagateWord u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (gl_existence130 u_1 u_3 u_4 u_5 u_9 u_10 x_1 u_11 u_12 u_13 u_6 u_7 u_8 u_14)))))

def gl_bk5 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) (u_12 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_existence100 u_1 u_2 u_4 u_6 u_3 u_5 u_7 x_1 u_9 u_10 u_8 u_11 u_12)))))

def gl_bkAdder4 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : α) (u_11 : GLBinaryRelation α) (u_12 : GLBinaryRelation α) (u_13 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_7 x_1) → (¬ (gl_existence107 u_1 u_2 u_3 u_5 u_6 u_7 u_8 u_9 u_4 x_1 u_13 u_11 u_10 u_12)))))

def gl_existence132 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : α) (u_10 : GLBinaryRelation α) (u_11 : α) (u_12 : α) (u_13 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_generateWord u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (gl_existence131 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9 x_1 u_10 u_11 u_12 u_13)))))

def gl_ks6 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_existence123 u_1 u_2 u_3 u_5 u_4 u_6 u_7 x_1 u_8 u_9 u_10)))))

def gl_and53 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : α) (u_12 : α) (u_13 : GLBinaryRelation α) (u_14 : GLBinaryRelation α) (u_15 : GLBinaryRelation α) : Prop :=
  ((((gl_bk5 u_1 u_2 u_3 u_4 u_5 u_6 u_5 u_7 u_8 u_9 u_8 u_10) ∧ (u_8 u_4 u_11)) ∧ (u_9 u_4 u_4)) ∧ (gl_sumWord u_1 u_2 u_4 u_5 u_12 u_13 u_14 u_10 u_15))

def gl_existence101 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) (u_12 : α) (u_13 : GLBinaryRelation α) (u_14 : GLBinaryRelation α) (u_15 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_bk5 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9 u_10 u_11 x_1) → (¬ (gl_bk1 u_1 u_2 u_3 u_4 u_5 u_6 u_12 u_7 u_13 u_14 x_1 u_15)))))

def gl_existence133 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : α) (u_6 : GLBinaryRelation α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : α) (u_10 : α) (u_11 : α) (u_12 : GLBinaryRelation α) (u_13 : GLBinaryRelation α) (u_14 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_ks6 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1 u_9) → (¬ (gl_and56 u_3 u_10 u_6 u_7 u_1 u_2 u_4 u_11 u_12 u_13 u_8 u_14)))))

def gl_ksAdder5 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) (u_12 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_6 x_1) → (¬ (gl_existence132 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1 u_10 u_12 u_9 u_11)))))

def gl_existence102 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) (u_12 : α) (u_13 : GLBinaryRelation α) (u_14 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_classLevel u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9 u_10 u_11 x_1) → (¬ (gl_existence101 u_1 u_2 u_3 u_4 u_5 u_6 u_8 u_12 u_11 x_1 u_13 u_7 u_9 u_10 u_14)))))

def gl_existence108 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLTernaryRelation α) (u_10 : α) (u_11 : α) (u_12 : GLBinaryRelation α) (u_13 : GLBinaryRelation α) (u_14 : α) (u_15 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_propagateWord u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (gl_and53 u_1 u_3 u_9 u_4 u_5 u_10 u_11 u_12 x_1 u_13 u_14 u_6 u_7 u_8 u_15)))))

def gl_existence134 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) (u_12 : α) (u_13 : α) (u_14 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_propagateWord u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (gl_existence133 u_1 u_3 u_4 u_5 u_9 u_10 x_1 u_11 u_12 u_13 u_6 u_7 u_8 u_14)))))

def gl_existence103 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : α) (u_4 : α) (u_5 : GLTernaryRelation α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : α) (u_12 : GLBinaryRelation α) (u_13 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_sequence u_1 u_2 u_3 u_4 x_1) → (¬ (gl_existence102 u_1 u_2 u_5 u_3 u_6 u_4 u_7 u_8 u_9 u_10 x_1 u_11 u_12 u_13)))))

def gl_existence109 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLTernaryRelation α) (u_10 : α) (u_11 : α) (u_12 : GLBinaryRelation α) (u_13 : α) (u_14 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_generateWord u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (gl_existence108 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9 u_10 u_11 x_1 u_12 u_13 u_14)))))

def gl_existence135 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : α) (u_10 : GLBinaryRelation α) (u_11 : α) (u_12 : α) (u_13 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_generateWord u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (gl_existence134 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9 x_1 u_10 u_11 u_12 u_13)))))

def gl_bk6 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) (u_12 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_1 x_1) → (¬ (gl_existence103 u_1 u_2 u_4 u_6 u_3 u_5 u_7 x_1 u_9 u_10 u_8 u_11 u_12)))))

def gl_bkAdder5 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : α) (u_11 : GLBinaryRelation α) (u_12 : GLBinaryRelation α) (u_13 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_7 x_1) → (¬ (gl_existence109 u_1 u_2 u_3 u_5 u_6 u_7 u_8 u_9 u_4 x_1 u_13 u_11 u_10 u_12)))))

def gl_ksAdder6 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : α) (u_10 : GLBinaryRelation α) (u_11 : GLBinaryRelation α) (u_12 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_6 x_1) → (¬ (gl_existence135 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1 u_10 u_12 u_9 u_11)))))

def gl_and54 {α : Type u} (u_1 : GLSet α) (u_2 : GLTernaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : GLBinaryRelation α) (u_11 : α) (u_12 : α) (u_13 : GLBinaryRelation α) (u_14 : GLBinaryRelation α) (u_15 : GLBinaryRelation α) : Prop :=
  ((((gl_bk6 u_1 u_2 u_3 u_4 u_5 u_6 u_5 u_7 u_8 u_9 u_8 u_10) ∧ (u_8 u_4 u_11)) ∧ (u_9 u_4 u_4)) ∧ (gl_sumWord u_1 u_2 u_4 u_5 u_12 u_13 u_14 u_10 u_15))

def gl_existence110 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLTernaryRelation α) (u_10 : α) (u_11 : α) (u_12 : GLBinaryRelation α) (u_13 : GLBinaryRelation α) (u_14 : α) (u_15 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_propagateWord u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (gl_and54 u_1 u_3 u_9 u_4 u_5 u_10 u_11 u_12 x_1 u_13 u_14 u_6 u_7 u_8 u_15)))))

def gl_existence111 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : α) (u_5 : α) (u_6 : α) (u_7 : GLBinaryRelation α) (u_8 : GLBinaryRelation α) (u_9 : GLTernaryRelation α) (u_10 : α) (u_11 : α) (u_12 : GLBinaryRelation α) (u_13 : α) (u_14 : GLBinaryRelation α) : Prop :=
  (¬ (∀ (x_1 : GLBinaryRelation α), ((gl_generateWord u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 x_1) → (¬ (gl_existence110 u_1 u_2 u_3 u_4 u_5 u_6 u_7 u_8 u_9 u_10 u_11 x_1 u_12 u_13 u_14)))))

def gl_bkAdder6 {α : Type u} (u_1 : GLSet α) (u_2 : GLBinaryRelation α) (u_3 : GLTernaryRelation α) (u_4 : GLTernaryRelation α) (u_5 : α) (u_6 : α) (u_7 : α) (u_8 : GLBinaryRelation α) (u_9 : GLBinaryRelation α) (u_10 : α) (u_11 : GLBinaryRelation α) (u_12 : GLBinaryRelation α) (u_13 : α) : Prop :=
  (¬ (∀ (x_1 : α), ((u_2 u_7 x_1) → (¬ (gl_existence111 u_1 u_2 u_3 u_5 u_6 u_7 u_8 u_9 u_4 x_1 u_13 u_11 u_10 u_12)))))

end GLExport
