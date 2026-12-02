(quotient[N,+,*,a,d,q]) :=
!(>[r]
	(in[r,N])
	(>[t]
		(in[t,N])
		!(&
			(&(in3[q,d,t,*])(in3[t,r,a,+]))
			(strictOrder[N,+,r,d])
		)
	)
)