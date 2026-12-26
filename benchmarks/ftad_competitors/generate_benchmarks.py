"""Generate reproducible non-AI symbolic competitor benchmarks for the FTAD paper.

Produces three clean, native-encoding benchmark suites under benchmarks/ftad_competitors/generated/:
  - suite_a: 8 escalating cold FTA milestones (native algebraic Nat + ListNat in standard
             SMT-LIB 2.6 accepted uniformly by Vampire 5.1.2, cvc5 1.5.0, and Z3 5.5.0;
             plus first-order TPTP FOF for E Prover 3.6.5).
  - suite_b: 25-step dependency-ordered Mode-1 FTA lemma ladder (native algebraic Nat + ListNat)
             from basic order/divisibility through remainder, Bezout, Euclid's lemma, least prime
             divisor, FTA existence (I4), and FTA uniqueness (I5), giving each step all prior steps
             as axioms (strictly more guidance than GL's unordered Mode 1).
  - suite_c: Layer 1 Peano arithmetic inputs for symbolic theory explorers TheSy and CCLemma.
"""
from __future__ import annotations

from pathlib import Path

OUT = Path(__file__).resolve().parent / "generated"

# ---------------------------------------------------------------------------
# Shared native SMT-LIB 2.6 theory header (universally accepted by Vampire, cvc5, Z3)
# Uses native algebraic datatypes Nat and ListNat with standard SMT-LIB 2.6
# define-fun-rec recursive definitions (enabling Vampire's recursion-guided
# induction as well as cvc5's inductive reasoning).
# ---------------------------------------------------------------------------
SMT_PREAMBLE = """\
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
"""

# ---------------------------------------------------------------------------
# Shared TPTP FOF theory header for E Prover 3.6.5
# ---------------------------------------------------------------------------
TPTP_PREAMBLE = """\
% Peano axioms and proved Peano arithmetic laws (matching GL's Peano batch)
fof(peano_s_ne_0, axiom, ![X]: s(X) != z).
fof(peano_s_inj, axiom, ![X,Y]: (s(X) = s(Y) => X = Y)).
fof(n1_def, axiom, n1 = s(z)).
fof(n2_def, axiom, n2 = s(s(z))).

fof(add_z_l, axiom, ![X]: add(z, X) = X).
fof(add_s_l, axiom, ![X,Y]: add(s(X), Y) = s(add(X, Y))).
fof(add_z_r, axiom, ![X]: add(X, z) = X).
fof(add_s_r, axiom, ![X,Y]: add(X, s(Y)) = s(add(X, Y))).
fof(add_comm, axiom, ![X,Y]: add(X, Y) = add(Y, X)).
fof(add_assoc, axiom, ![X,Y,Z]: add(add(X, Y), Z) = add(X, add(Y, Z))).
fof(add_cancel, axiom, ![X,Y,Z]: (add(X, Z) = add(Y, Z) => X = Y)).

fof(mul_z_l, axiom, ![X]: mul(z, X) = z).
fof(mul_s_l, axiom, ![X,Y]: mul(s(X), Y) = add(Y, mul(X, Y))).
fof(mul_z_r, axiom, ![X]: mul(X, z) = z).
fof(mul_1_r, axiom, ![X]: mul(X, n1) = X).
fof(mul_1_l, axiom, ![X]: mul(n1, X) = X).
fof(mul_comm, axiom, ![X,Y]: mul(X, Y) = mul(Y, X)).
fof(mul_assoc, axiom, ![X,Y,Z]: mul(mul(X, Y), Z) = mul(X, mul(Y, Z))).
fof(mul_distrib, axiom, ![X,Y,Z]: mul(X, add(Y, Z)) = add(mul(X, Y), mul(X, Z))).
fof(mul_zero_prod, axiom, ![X,Y]: (mul(X, Y) = z => (X = z | Y = z))).
fof(mul_cancel, axiom, ![X,Y,Z]: ((Z != z & mul(X, Z) = mul(Y, Z)) => X = Y)).

% List constructors and product/membership/prime-list/nonincreasing definitions
fof(list_disj, axiom, ![H,T]: cons(H, T) != nil).
fof(list_inj, axiom, ![H1,T1,H2,T2]: (cons(H1, T1) = cons(H2, T2) => (H1 = H2 & T1 = T2))).
fof(prod_nil, axiom, prod(nil) = n1).
fof(prod_cons, axiom, ![H,T]: prod(cons(H, T)) = mul(H, prod(T))).
fof(in_nil, axiom, ![X]: ~in_list(X, nil)).
fof(in_cons, axiom, ![X,H,T]: (in_list(X, cons(H, T)) <=> (X = H | in_list(X, T)))).
fof(pl_nil, axiom, prime_list(nil)).
fof(pl_cons, axiom, ![H,T]: (prime_list(cons(H, T)) <=> (is_prime(H) & prime_list(T)))).
fof(ni_nil, axiom, noninc(nil)).
fof(ni_single, axiom, ![H]: noninc(cons(H, nil))).
fof(ni_cons, axiom, ![H1,H2,T]: (noninc(cons(H1, cons(H2, T))) <=> (le(H2, H1) & noninc(cons(H2, T))))).

% FTA definitions
fof(le_def, axiom, ![X,Y]: (le(X, Y) <=> ?[K]: add(X, K) = Y)).
fof(lt_def, axiom, ![X,Y]: (lt(X, Y) <=> (le(X, Y) & X != Y))).
fof(dvd_def, axiom, ![D,N]: (dvd(D, N) <=> ?[K]: mul(D, K) = N)).
fof(prime_def, axiom, ![P]: (is_prime(P) <=> (le(n2, P) & ![D]: (dvd(D, P) => (D = n1 | D = P))))).
fof(coprime_def, axiom, ![A,B]: (coprime(A, B) <=> ![D]: ((dvd(D, A) & dvd(D, B)) => D = n1))).
fof(bez1_def, axiom, ![A,B]: (bez1(A, B) <=> ?[X,Y]: (add(mul(B, Y), n1) = mul(A, X) | add(mul(A, X), n1) = mul(B, Y)))).
fof(rem_def, axiom, ![A,D,R]: (rem_rel(A, D, R) <=> ?[Q]: (add(mul(Q, D), R) = A & lt(R, D)))).
fof(pfs_def, axiom, ![XS,N]: (prime_factor_seq(XS, N) <=> (XS != nil & prime_list(XS) & noninc(XS) & prod(XS) = N))).
"""

SUITE_A = [
    ("M1_div_trans",
     "(forall ((a Nat) (b Nat) (c Nat)) (=> (and (dvd a b) (dvd b c)) (dvd a c)))",
     "![A,B,C]: ((dvd(A, B) & dvd(B, C)) => dvd(A, C))"),
    ("M2_div_add",
     "(forall ((d Nat) (a Nat) (b Nat)) (=> (and (dvd d a) (dvd d b)) (dvd d (add a b))))",
     "![D,A,B]: ((dvd(D, A) & dvd(D, B)) => dvd(D, add(A, B)))"),
    ("M3_rem_exist",
     "(forall ((a Nat) (d Nat)) (=> (le n1 d) (exists ((r Nat)) (rem_rel a d r))))",
     "![A,D]: (le(n1, D) => ?[R]: rem_rel(A, D, R))"),
    ("M4_bezout",
     "(forall ((a Nat) (b Nat)) (=> (coprime a b) (bez1 a b)))",
     "![A,B]: (coprime(A, B) => bez1(A, B))"),
    ("M5_euclid",
     "(forall ((p Nat) (a Nat) (b Nat)) (=> (and (is_prime p) (dvd p (mul a b))) (or (dvd p a) (dvd p b))))",
     "![P,A,B]: ((is_prime(P) & dvd(P, mul(A, B))) => (dvd(P, A) | dvd(P, B)))"),
    ("M6_min_div_prime",
     "(forall ((n Nat)) (=> (le n2 n) (exists ((p Nat)) (and (is_prime p) (dvd p n)))))",
     "![N]: (le(n2, N) => ?[P]: (is_prime(P) & dvd(P, N)))"),
    ("M7_fta_exist",
     "(forall ((n Nat)) (=> (le n2 n) (exists ((xs ListNat)) (prime_factor_seq xs n))))",
     "![N]: (le(n2, N) => ?[XS]: prime_factor_seq(XS, N))"),
    ("M8_fta_unique",
     "(forall ((xs ListNat) (ys ListNat) (n Nat)) (=> (and (prime_factor_seq xs n) (prime_factor_seq ys n)) (= xs ys)))",
     "![XS,YS,N]: ((prime_factor_seq(XS, N) & prime_factor_seq(YS, N)) => XS = YS)"),
]

SUITE_B = [
    ("L01_le_refl", "(forall ((a Nat)) (le a a))", "![A]: le(A, A)"),
    ("L02_le_trans", "(forall ((a Nat) (b Nat) (c Nat)) (=> (and (le a b) (le b c)) (le a c)))",
     "![A,B,C]: ((le(A, B) & le(B, C)) => le(A, C))"),
    ("L03_le_antisym", "(forall ((a Nat) (b Nat)) (=> (and (le a b) (le b a)) (= a b)))",
     "![A,B]: ((le(A, B) & le(B, A)) => A = B)"),
    ("L04_le_total", "(forall ((a Nat) (b Nat)) (or (le a b) (le b a)))",
     "![A,B]: (le(A, B) | le(B, A))"),
    ("L05_lt_irrefl", "(forall ((a Nat)) (not (lt a a)))", "![A]: ~lt(A, A)"),
    ("L06_lt_succ_le", "(forall ((a Nat) (b Nat)) (=> (lt a (S b)) (le a b)))",
     "![A,B]: (lt(A, s(B)) => le(A, B))"),
    ("L07_le_add_mono", "(forall ((a Nat) (b Nat) (c Nat)) (=> (le a b) (le (add a c) (add b c))))",
     "![A,B,C]: (le(A, B) => le(add(A, C), add(B, C)))"),
    ("L08_le_mul_mono", "(forall ((a Nat) (b Nat) (c Nat)) (=> (le a b) (le (mul a c) (mul b c))))",
     "![A,B,C]: (le(A, B) => le(mul(A, C), mul(B, C)))"),
    ("L09_dvd_refl", "(forall ((a Nat)) (dvd a a))", "![A]: dvd(A, A)"),
    ("L10_dvd_trans", "(forall ((a Nat) (b Nat) (c Nat)) (=> (and (dvd a b) (dvd b c)) (dvd a c)))",
     "![A,B,C]: ((dvd(A, B) & dvd(B, C)) => dvd(A, C))"),
    ("L11_dvd_add", "(forall ((d Nat) (a Nat) (b Nat)) (=> (and (dvd d a) (dvd d b)) (dvd d (add a b))))",
     "![D,A,B]: ((dvd(D, A) & dvd(D, B)) => dvd(D, add(A, B)))"),
    ("L12_dvd_sub", "(forall ((d Nat) (a Nat) (b Nat) (c Nat)) (=> (and (= (add a b) c) (dvd d b) (dvd d c)) (dvd d a)))",
     "![D,A,B,C]: ((add(A, B) = C & dvd(D, B) & dvd(D, C)) => dvd(D, A))"),
    ("L13_dvd_le", "(forall ((a Nat) (b Nat)) (=> (and (dvd a b) (le n1 b)) (le a b)))",
     "![A,B]: ((dvd(A, B) & le(n1, B)) => le(A, B))"),
    ("L14_mul_lt_factor", "(forall ((a Nat) (b Nat) (c Nat)) (=> (and (= (mul a b) c) (le n2 b) (le n1 c)) (lt a c)))",
     "![A,B,C]: ((mul(A, B) = C & le(n2, B) & le(n1, C)) => lt(A, C))"),
    ("L15_rem_exist", "(forall ((a Nat) (d Nat)) (=> (le n1 d) (exists ((r Nat)) (rem_rel a d r))))",
     "![A,D]: (le(n1, D) => ?[R]: rem_rel(A, D, R))"),
    ("L16_coprime_step", "(forall ((a Nat) (b Nat) (c Nat) (d Nat)) (=> (and (= (add a b) c) (dvd d b) (coprime c d)) (coprime d a)))",
     "![A,B,C,D]: ((add(A, B) = C & dvd(D, B) & coprime(C, D)) => coprime(D, A))"),
    ("L17_bezout", "(forall ((a Nat) (b Nat)) (=> (coprime a b) (bez1 a b)))",
     "![A,B]: (coprime(A, B) => bez1(A, B))"),
    ("L18_bezout_euclid", "(forall ((a Nat) (b Nat) (c Nat)) (=> (and (bez1 a b) (dvd a (mul b c))) (dvd a c)))",
     "![A,B,C]: ((bez1(A, B) & dvd(A, mul(B, C))) => dvd(A, C))"),
    ("L19_prime_not_dvd_coprime", "(forall ((p Nat) (a Nat)) (=> (and (is_prime p) (not (dvd p a))) (coprime p a)))",
     "![P,A]: ((is_prime(P) & ~dvd(P, A)) => coprime(P, A))"),
    ("L20_euclid", "(forall ((p Nat) (a Nat) (b Nat)) (=> (and (is_prime p) (dvd p (mul a b))) (or (dvd p a) (dvd p b))))",
     "![P,A,B]: ((is_prime(P) & dvd(P, mul(A, B))) => (dvd(P, A) | dvd(P, B)))"),
    ("L21_prime_divisor_exists", "(forall ((n Nat)) (=> (le n2 n) (exists ((p Nat)) (and (is_prime p) (dvd p n)))))",
     "![N]: (le(n2, N) => ?[P]: (is_prime(P) & dvd(P, N)))"),
    ("L22_prime_in_prod", "(forall ((p Nat) (xs ListNat)) (=> (and (is_prime p) (prime_list xs) (dvd p (prod xs))) (in_list p xs)))",
     "![P,XS]: ((is_prime(P) & prime_list(XS) & dvd(P, prod(XS))) => in_list(P, XS))"),
    ("L23_noninc_head_max", "(forall ((h Nat) (t ListNat) (x Nat)) (=> (and (noninc (Cons h t)) (in_list x (Cons h t))) (le x h)))",
     "![H,T,X]: ((noninc(cons(H, T)) & in_list(X, cons(H, T))) => le(X, H))"),
    ("L24_fta_exist", "(forall ((n Nat)) (=> (le n2 n) (exists ((xs ListNat)) (prime_factor_seq xs n))))",
     "![N]: (le(n2, N) => ?[XS]: prime_factor_seq(XS, N))"),
    ("L25_fta_unique", "(forall ((xs ListNat) (ys ListNat) (n Nat)) (=> (and (prime_factor_seq xs n) (prime_factor_seq ys n)) (= xs ys)))",
     "![XS,YS,N]: ((prime_factor_seq(XS, N) & prime_factor_seq(YS, N)) => XS = YS)"),
]

THESY_PEANO_GL = """\
(datatype Nat () ((succ Nat Nat) (zero Nat)))

(declare-fun plus (Nat Nat) Nat)
(=> plus_base (plus zero ?n) ?n)
(=> plus_ind_1 (plus (succ ?n) ?m) (succ (plus ?n ?m)))
(=> plus_ind_2 (succ (plus ?n ?m)) (plus (succ ?n) ?m))

(declare-fun mult (Nat Nat) Nat)
(=> mult_base (mult zero ?n) zero)
(=> mult_ind_1 (mult (succ ?n) ?m) (plus (mult ?n ?m) ?m))
(=> mult_ind_2 (plus (mult ?n ?m) ?m) (mult (succ ?n) ?m))
"""

CCLEMMA_PEANO_GL = """\
(
(data Nat (Z S))
(:: Z Nat)
(:: S (-> (Nat) Nat))

(:: add (-> (Nat Nat) Nat))
(let add (Z ?y) ?y)
(let add ((S ?x) ?y) (S (add ?x ?y)))

(:: mul (-> (Nat Nat) Nat))
(let mul (Z ?y) Z)
(let mul ((S ?x) ?y) (add (mul ?x ?y) ?y))

(=== add_zero_r (x) (Nat)
  (add x Z)
  x
)

(=== add_comm (x y) (Nat Nat)
  (add x y)
  (add y x)
)

(=== add_assoc (x y z) (Nat Nat Nat)
  (add (add x y) z)
  (add x (add y z))
)

(=== mul_zero_r (x) (Nat)
  (mul x Z)
  Z
)

(=== mul_one_l (x) (Nat)
  (mul (S Z) x)
  x
)

(=== mul_one_r (x) (Nat)
  (mul x (S Z))
  x
)

(=== mul_distrib_r (x y z) (Nat Nat Nat)
  (mul (add x y) z)
  (add (mul x z) (mul y z))
)

(=== mul_comm (x y) (Nat Nat)
  (mul x y)
  (mul y x)
)

(=== mul_assoc (x y z) (Nat Nat Nat)
  (mul (mul x y) z)
  (mul x (mul y z))
)
)
"""


def write_all() -> None:
    for sub in ("suite_a/smt", "suite_a/tptp", "suite_b/smt", "suite_b/tptp", "suite_c"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    for name, smt_formula, tptp_formula in SUITE_A:
        smt_text = f"{SMT_PREAMBLE}\n; Target: {name}\n(assert (not {smt_formula}))\n(check-sat)\n"
        (OUT / "suite_a" / "smt" / f"{name}.smt2").write_text(smt_text, encoding="utf-8", newline="\n")

        tptp_text = f"{TPTP_PREAMBLE}\n% Target: {name}\nfof({name.lower()}, conjecture, {tptp_formula}).\n"
        (OUT / "suite_a" / "tptp" / f"{name}.p").write_text(tptp_text, encoding="utf-8", newline="\n")

    smt_axioms: list[str] = []
    tptp_axioms: list[str] = []
    for name, smt_formula, tptp_formula in SUITE_B:
        prior_smt = "\n".join(smt_axioms)
        smt_text = (
            f"{SMT_PREAMBLE}\n; Preceding ladder lemmas\n{prior_smt}\n\n"
            f"; Target: {name}\n(assert (not {smt_formula}))\n(check-sat)\n"
        )
        (OUT / "suite_b" / "smt" / f"{name}.smt2").write_text(smt_text, encoding="utf-8", newline="\n")

        prior_tptp = "\n".join(tptp_axioms)
        tptp_text = (
            f"{TPTP_PREAMBLE}\n% Preceding ladder lemmas\n{prior_tptp}\n\n"
            f"% Target: {name}\nfof({name.lower()}, conjecture, {tptp_formula}).\n"
        )
        (OUT / "suite_b" / "tptp" / f"{name}.p").write_text(tptp_text, encoding="utf-8", newline="\n")

        smt_axioms.append(f"(assert {smt_formula}) ; {name}")
        tptp_axioms.append(f"fof(ax_{name.lower()}, axiom, {tptp_formula}).")

    (OUT / "suite_c" / "peano_gl.th").write_text(THESY_PEANO_GL, encoding="utf-8", newline="\n")
    (OUT / "suite_c" / "peano_gl.ceg").write_text(CCLEMMA_PEANO_GL, encoding="utf-8", newline="\n")
    print(f"Generated {len(SUITE_A)} Suite A, {len(SUITE_B)} Suite B, and 2 Suite C benchmark files under {OUT}")


if __name__ == "__main__":
    write_all()
