(set-logic UFDT)
(declare-datatypes ((Nat 0)) (((Z) (S (pred Nat)))))
(declare-datatypes ((ListNat 0)) (((Nil) (Cons (hd Nat) (tl ListNat)))))

(declare-const n0 Nat)
(declare-const n1 Nat)
(declare-const n2 Nat)
(assert (= n0 Z))
(assert (= n1 (S Z)))
(assert (= n2 (S (S Z))))

(define-fun-rec add ((x Nat) (y Nat)) Nat
  (match x (
    (Z y)
    ((S x1) (S (add x1 y)))
  )))

(define-fun-rec mul ((x Nat) (y Nat)) Nat
  (match x (
    (Z Z)
    ((S x1) (add y (mul x1 y)))
  )))

(define-fun-rec prod ((xs ListNat)) Nat
  (match xs (
    (Nil (S Z))
    ((Cons h t) (mul h (prod t)))
  )))

; Proved Peano arithmetic laws (supplied as background, matching GL's Peano batch)
(assert (forall ((x Nat)) (= (add x Z) x)))
(assert (forall ((x Nat) (y Nat)) (= (add x (S y)) (S (add x y)))))
(assert (forall ((x Nat) (y Nat)) (= (add x y) (add y x))))
(assert (forall ((x Nat) (y Nat) (z Nat)) (= (add (add x y) z) (add x (add y z)))))
(assert (forall ((x Nat) (y Nat) (z Nat)) (=> (= (add x z) (add y z)) (= x y))))
(assert (forall ((x Nat)) (= (mul x Z) Z)))
(assert (forall ((x Nat)) (= (mul x n1) x)))
(assert (forall ((x Nat)) (= (mul n1 x) x)))
(assert (forall ((x Nat) (y Nat)) (= (mul x y) (mul y x))))
(assert (forall ((x Nat) (y Nat) (z Nat)) (= (mul (mul x y) z) (mul x (mul y z)))))
(assert (forall ((x Nat) (y Nat) (z Nat)) (= (mul x (add y z)) (add (mul x y) (mul x z)))))
(assert (forall ((x Nat) (y Nat)) (=> (= (mul x y) Z) (or (= x Z) (= y Z)))))
(assert (forall ((x Nat) (y Nat) (z Nat)) (=> (and (not (= z Z)) (= (mul x z) (mul y z))) (= x y))))

; FTA relational definitions (matching GL's MPL definitions)
(declare-fun le (Nat Nat) Bool)
(assert (forall ((x Nat) (y Nat)) (= (le x y) (exists ((k Nat)) (= (add x k) y)))))

(declare-fun lt (Nat Nat) Bool)
(assert (forall ((x Nat) (y Nat)) (= (lt x y) (and (le x y) (not (= x y))))))

(declare-fun dvd (Nat Nat) Bool)
(assert (forall ((d Nat) (n Nat)) (= (dvd d n) (exists ((k Nat)) (= (mul d k) n)))))

(declare-fun is_prime (Nat) Bool)
(assert (forall ((p Nat))
  (= (is_prime p)
     (and (le n2 p)
          (forall ((d Nat)) (=> (dvd d p) (or (= d n1) (= d p))))))))

(declare-fun coprime (Nat Nat) Bool)
(assert (forall ((a Nat) (b Nat))
  (= (coprime a b)
     (forall ((d Nat)) (=> (and (dvd d a) (dvd d b)) (= d n1))))))

(declare-fun bez1 (Nat Nat) Bool)
(assert (forall ((a Nat) (b Nat))
  (= (bez1 a b)
     (exists ((x Nat) (y Nat))
       (or (= (add (mul b y) n1) (mul a x))
           (= (add (mul a x) n1) (mul b y)))))))

(declare-fun rem_rel (Nat Nat Nat) Bool)
(assert (forall ((a Nat) (d Nat) (r Nat))
  (= (rem_rel a d r)
     (exists ((q Nat)) (and (= (add (mul q d) r) a) (lt r d))))))

(define-fun-rec in_list ((x Nat) (xs ListNat)) Bool
  (match xs (
    (Nil false)
    ((Cons h t) (or (= x h) (in_list x t)))
  )))

(define-fun-rec prime_list ((xs ListNat)) Bool
  (match xs (
    (Nil true)
    ((Cons h t) (and (is_prime h) (prime_list t)))
  )))

(define-fun-rec noninc ((xs ListNat)) Bool
  (match xs (
    (Nil true)
    ((Cons h t)
      (match t (
        (Nil true)
        ((Cons h2 t2) (and (le h2 h) (noninc t)))
      )))
  )))

(declare-fun prime_factor_seq (ListNat Nat) Bool)
(assert (forall ((xs ListNat) (n Nat))
  (= (prime_factor_seq xs n)
     (and (not (= xs Nil)) (prime_list xs) (noninc xs) (= (prod xs) n)))))

; Preceding ladder lemmas
(assert (forall ((a Nat)) (le a a))) ; L01_le_refl
(assert (forall ((a Nat) (b Nat) (c Nat)) (=> (and (le a b) (le b c)) (le a c)))) ; L02_le_trans
(assert (forall ((a Nat) (b Nat)) (=> (and (le a b) (le b a)) (= a b)))) ; L03_le_antisym
(assert (forall ((a Nat) (b Nat)) (or (le a b) (le b a)))) ; L04_le_total
(assert (forall ((a Nat)) (not (lt a a)))) ; L05_lt_irrefl
(assert (forall ((a Nat) (b Nat)) (=> (lt a (S b)) (le a b)))) ; L06_lt_succ_le
(assert (forall ((a Nat) (b Nat) (c Nat)) (=> (le a b) (le (add a c) (add b c))))) ; L07_le_add_mono
(assert (forall ((a Nat) (b Nat) (c Nat)) (=> (le a b) (le (mul a c) (mul b c))))) ; L08_le_mul_mono
(assert (forall ((a Nat)) (dvd a a))) ; L09_dvd_refl
(assert (forall ((a Nat) (b Nat) (c Nat)) (=> (and (dvd a b) (dvd b c)) (dvd a c)))) ; L10_dvd_trans
(assert (forall ((d Nat) (a Nat) (b Nat)) (=> (and (dvd d a) (dvd d b)) (dvd d (add a b))))) ; L11_dvd_add
(assert (forall ((d Nat) (a Nat) (b Nat) (c Nat)) (=> (and (= (add a b) c) (dvd d b) (dvd d c)) (dvd d a)))) ; L12_dvd_sub
(assert (forall ((a Nat) (b Nat)) (=> (and (dvd a b) (le n1 b)) (le a b)))) ; L13_dvd_le
(assert (forall ((a Nat) (b Nat) (c Nat)) (=> (and (= (mul a b) c) (le n2 b) (le n1 c)) (lt a c)))) ; L14_mul_lt_factor
(assert (forall ((a Nat) (d Nat)) (=> (le n1 d) (exists ((r Nat)) (rem_rel a d r))))) ; L15_rem_exist
(assert (forall ((a Nat) (b Nat) (c Nat) (d Nat)) (=> (and (= (add a b) c) (dvd d b) (coprime c d)) (coprime d a)))) ; L16_coprime_step
(assert (forall ((a Nat) (b Nat)) (=> (coprime a b) (bez1 a b)))) ; L17_bezout
(assert (forall ((a Nat) (b Nat) (c Nat)) (=> (and (bez1 a b) (dvd a (mul b c))) (dvd a c)))) ; L18_bezout_euclid
(assert (forall ((p Nat) (a Nat)) (=> (and (is_prime p) (not (dvd p a))) (coprime p a)))) ; L19_prime_not_dvd_coprime
(assert (forall ((p Nat) (a Nat) (b Nat)) (=> (and (is_prime p) (dvd p (mul a b))) (or (dvd p a) (dvd p b))))) ; L20_euclid
(assert (forall ((n Nat)) (=> (le n2 n) (exists ((p Nat)) (and (is_prime p) (dvd p n)))))) ; L21_prime_divisor_exists
(assert (forall ((p Nat) (xs ListNat)) (=> (and (is_prime p) (prime_list xs) (dvd p (prod xs))) (in_list p xs)))) ; L22_prime_in_prod
(assert (forall ((h Nat) (t ListNat) (x Nat)) (=> (and (noninc (Cons h t)) (in_list x (Cons h t))) (le x h)))) ; L23_noninc_head_max
(assert (forall ((n Nat)) (=> (le n2 n) (exists ((xs ListNat)) (prime_factor_seq xs n))))) ; L24_fta_exist

; Target: L25_fta_unique
(assert (not (forall ((xs ListNat) (ys ListNat) (n Nat)) (=> (and (prime_factor_seq xs n) (prime_factor_seq ys n)) (= xs ys)))))
(check-sat)
