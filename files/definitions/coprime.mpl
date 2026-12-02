(coprime[N,i0,s,*,a,b]) :=
(>[d]
	(in[d,N])
	(>[k1,k2]
		(&
			(in3[d,k1,a,*])
			(in3[d,k2,b,*])
		)
		(in2[i0,d,s])
	)
)