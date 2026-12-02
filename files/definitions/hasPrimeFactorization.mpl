(hasPrimeFactorization[N,s,+,*,i0,i1,i2,n]) :=
!(>[k]
	(in[k,N])
	(>[P]
		(sequence[N,+,i0,k,P])
		!(primeFactorSeq[N,s,+,*,i0,i1,i2,k,P,n])
	)
)
