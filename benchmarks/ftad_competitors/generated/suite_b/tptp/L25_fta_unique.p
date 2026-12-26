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

% Preceding ladder lemmas
fof(ax_l01_le_refl, axiom, ![A]: le(A, A)).
fof(ax_l02_le_trans, axiom, ![A,B,C]: ((le(A, B) & le(B, C)) => le(A, C))).
fof(ax_l03_le_antisym, axiom, ![A,B]: ((le(A, B) & le(B, A)) => A = B)).
fof(ax_l04_le_total, axiom, ![A,B]: (le(A, B) | le(B, A))).
fof(ax_l05_lt_irrefl, axiom, ![A]: ~lt(A, A)).
fof(ax_l06_lt_succ_le, axiom, ![A,B]: (lt(A, s(B)) => le(A, B))).
fof(ax_l07_le_add_mono, axiom, ![A,B,C]: (le(A, B) => le(add(A, C), add(B, C)))).
fof(ax_l08_le_mul_mono, axiom, ![A,B,C]: (le(A, B) => le(mul(A, C), mul(B, C)))).
fof(ax_l09_dvd_refl, axiom, ![A]: dvd(A, A)).
fof(ax_l10_dvd_trans, axiom, ![A,B,C]: ((dvd(A, B) & dvd(B, C)) => dvd(A, C))).
fof(ax_l11_dvd_add, axiom, ![D,A,B]: ((dvd(D, A) & dvd(D, B)) => dvd(D, add(A, B)))).
fof(ax_l12_dvd_sub, axiom, ![D,A,B,C]: ((add(A, B) = C & dvd(D, B) & dvd(D, C)) => dvd(D, A))).
fof(ax_l13_dvd_le, axiom, ![A,B]: ((dvd(A, B) & le(n1, B)) => le(A, B))).
fof(ax_l14_mul_lt_factor, axiom, ![A,B,C]: ((mul(A, B) = C & le(n2, B) & le(n1, C)) => lt(A, C))).
fof(ax_l15_rem_exist, axiom, ![A,D]: (le(n1, D) => ?[R]: rem_rel(A, D, R))).
fof(ax_l16_coprime_step, axiom, ![A,B,C,D]: ((add(A, B) = C & dvd(D, B) & coprime(C, D)) => coprime(D, A))).
fof(ax_l17_bezout, axiom, ![A,B]: (coprime(A, B) => bez1(A, B))).
fof(ax_l18_bezout_euclid, axiom, ![A,B,C]: ((bez1(A, B) & dvd(A, mul(B, C))) => dvd(A, C))).
fof(ax_l19_prime_not_dvd_coprime, axiom, ![P,A]: ((is_prime(P) & ~dvd(P, A)) => coprime(P, A))).
fof(ax_l20_euclid, axiom, ![P,A,B]: ((is_prime(P) & dvd(P, mul(A, B))) => (dvd(P, A) | dvd(P, B)))).
fof(ax_l21_prime_divisor_exists, axiom, ![N]: (le(n2, N) => ?[P]: (is_prime(P) & dvd(P, N)))).
fof(ax_l22_prime_in_prod, axiom, ![P,XS]: ((is_prime(P) & prime_list(XS) & dvd(P, prod(XS))) => in_list(P, XS))).
fof(ax_l23_noninc_head_max, axiom, ![H,T,X]: ((noninc(cons(H, T)) & in_list(X, cons(H, T))) => le(X, H))).
fof(ax_l24_fta_exist, axiom, ![N]: (le(n2, N) => ?[XS]: prime_factor_seq(XS, N))).

% Target: L25_fta_unique
fof(l25_fta_unique, conjecture, ![XS,YS,N]: ((prime_factor_seq(XS, N) & prime_factor_seq(YS, N)) => XS = YS)).
